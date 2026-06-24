/* -*- c++ -*- */
/*
 * Gqrx SDR: Software defined radio receiver powered by GNU Radio and Qt
 *           https://gqrx.dk/
 *
 * Copyright 2011-2013 Alexandru Csete OZ9AEC.
 *
 * Gqrx is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 3, or (at your option)
 * any later version.
 *
 * Gqrx is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with Gqrx; see the file COPYING.  If not, write to
 * the Free Software Foundation, Inc., 51 Franklin Street,
 * Boston, MA 02110-1301, USA.
 */
#include <math.h>
#include <volk/volk.h>
#include <gnuradio/io_signature.h>
#include <gnuradio/filter/firdes.h>
#include <gnuradio/gr_complex.h>
#include <gnuradio/fft/fft.h>
#include "dsp/rx_fft.h"
#include <algorithm>

namespace
{
unsigned int clamp_complex_fft_size(unsigned int fftsize)
{
    return std::max(1U, std::min(fftsize, (unsigned int)MAX_FFT_SIZE));
}

unsigned int clamp_audio_fft_size(unsigned int fftsize)
{
    return std::max(1U, std::min(fftsize, (unsigned int)AUDIO_BUFFER_SIZE));
}
}


rx_fft_c_sptr make_rx_fft_c (unsigned int fftsize, double quad_rate,
                             int wintype, bool normalize_energy)
{
    return gnuradio::get_initial_sptr(new rx_fft_c (fftsize, quad_rate,
                                                   wintype, normalize_energy));
}

/*! \brief Create receiver FFT object.
 *  \param fftsize The FFT size.
 *  \param wintype The window type (see gr::fft::window::win_type).
 *  \param normalize_energy Normalize window for energy instead of amplitude.
 *
 */
rx_fft_c::rx_fft_c(unsigned int fftsize, double quad_rate, int wintype, bool normalize_energy)
    : gr::sync_block ("rx_fft_c",
          gr::io_signature::make(1, 1, sizeof(gr_complex)),
          gr::io_signature::make(0, 0, 0)),
      d_fftsize(clamp_complex_fft_size(fftsize)),
      d_startup_samples(0),
      d_quadrate(quad_rate),
      d_wintype(-1),
      d_normalize_energy(false)
{

    /* create FFT object */
#if GNURADIO_VERSION < 0x030900
    d_fft = new gr::fft::fft_complex(d_fftsize, true);
#else
    d_fft = new gr::fft::fft_complex_fwd(d_fftsize);
#endif

    /* allocate circular buffer */
#if GNURADIO_VERSION < 0x031000
    d_writer = gr::make_buffer(MAX_FFT_SIZE * 2, sizeof(gr_complex));
#else
    d_writer = gr::make_buffer(MAX_FFT_SIZE * 2, sizeof(gr_complex), 1, 1);
#endif
    d_reader = gr::buffer_add_reader(d_writer, 0);

    memset(d_writer->write_pointer(), 0, sizeof(gr_complex) * MAX_FFT_SIZE);
    d_writer->update_write_pointer(MAX_FFT_SIZE);

    /* create FFT window */
    set_window_type(wintype, normalize_energy);
}

rx_fft_c::~rx_fft_c()
{
    delete d_fft;
}

/*! \brief Receiver FFT work method.
 *  \param noutput_items
 *  \param input_items
 *  \param output_items
 *
 * This method does nothing except throwing the incoming samples into the
 * circular buffer.
 * FFT is only executed when the GUI asks for new FFT data via get_fft_data().
 */
int rx_fft_c::work(int noutput_items,
                   gr_vector_const_void_star &input_items,
                   gr_vector_void_star &output_items)
{
    const gr_complex *in = (const gr_complex*)input_items[0];
    (void) output_items;

    /* just throw new samples into the buffer */
    int items_to_copy = std::min(noutput_items, (int)d_writer->bufsize());
    if (items_to_copy < noutput_items)
        in += (noutput_items - items_to_copy);

    {
        std::lock_guard<std::mutex> lock(d_in_mutex);

        if (d_writer->space_available() < items_to_copy)
            d_reader->update_read_pointer(items_to_copy - d_writer->space_available());
        memcpy(d_writer->write_pointer(), in, sizeof(gr_complex) * items_to_copy);
        d_writer->update_write_pointer(items_to_copy);

        if (d_startup_samples < d_writer->bufsize())
            d_startup_samples += items_to_copy;
    }

    return noutput_items;
}

/*! \brief Get FFT data.
 *  \param fftPoints Buffer to copy FFT data
 *
 * The reader is advanced by the exact number of samples that have arrived
 * since the previous FFT. This keeps the FFT window locked to the sample
 * stream instead of a jittery wall clock. If no new samples are available,
 * return without repeating the previous transform.
 */
int rx_fft_c::get_fft_data(float* fftPoints)
{
    {
        std::lock_guard<std::mutex> lock(d_in_mutex);

        const int advance = (int)d_reader->items_available() - MAX_FFT_SIZE;
        if (advance <= 0)
            return -1;

        d_reader->update_read_pointer(advance);

        if (d_startup_samples < d_fftsize)
            return -1;

        apply_window(d_fftsize);
    }

    /* compute FFT */
    d_fft->execute();

    const std::complex<float> *fftOut = d_fft->get_outbuf();

    // Shifted mag^2(FFT)
    for (unsigned int i = 0; i < d_fftsize/2; ++i)
        fftPoints[i] = static_cast<float>(std::norm(fftOut[i + d_fftsize/2]));
    for (unsigned int i = d_fftsize/2; i < d_fftsize; ++i)
        fftPoints[i] = static_cast<float>(std::norm(fftOut[i - d_fftsize/2]));

    return 0;
}

/*! \brief Compute FFT on the available input data.
 *  \param data_in The data to compute FFT on.
 *  \param size The size of data_in.
 *
 * Note that this function does not lock the mutex since the caller, get_fft_data()
 * has already locked it.
 */
void rx_fft_c::apply_window(unsigned int size)
{
    /* apply window, if any */
    gr_complex * p = (gr_complex *)d_reader->read_pointer();
    p += (MAX_FFT_SIZE - d_fftsize);
    if (d_window.size())
    {
        gr_complex *dst = d_fft->get_inbuf();
        volk_32fc_32f_multiply_32fc(dst, p, &d_window[0], size);
    }
    else
    {
        memcpy(d_fft->get_inbuf(), p, sizeof(gr_complex)*size);
    }
}

/*! \brief Set new FFT size. */
void rx_fft_c::set_fft_size(unsigned int fftsize)
{
    fftsize = clamp_complex_fft_size(fftsize);

    if (fftsize != d_fftsize)
    {
        d_fftsize = fftsize;

        /* reset FFT object (also reset FFTW plan) */
        delete d_fft;
#if GNURADIO_VERSION < 0x030900
        d_fft = new gr::fft::fft_complex(d_fftsize, true);
#else
        d_fft = new gr::fft::fft_complex_fwd(d_fftsize);
#endif

        update_window();
    }
}

/*! \brief Set new quadrature rate. */
void rx_fft_c::set_quad_rate(double quad_rate)
{
    d_quadrate = quad_rate;
}

/*! \brief Set new window type. */
void rx_fft_c::set_window_type(int wintype, bool normalize_energy)
{
    if ((wintype < gr::fft::window::WIN_HAMMING) || wintype > gr::fft::window::WIN_FLATTOP)
    {
        wintype = gr::fft::window::WIN_HAMMING;
    }

    if (wintype != d_wintype || normalize_energy != d_normalize_energy)
    {
        d_wintype = wintype;
        d_normalize_energy = normalize_energy;
        update_window();
    }
}

void rx_fft_c::update_window()
{
    float factor;

    d_window.clear();
    d_window = gr::fft::window::build((gr::fft::window::win_type)d_wintype, d_fftsize, 6.76);
    d_window.resize(d_fftsize);

    // Normalize using average of window for amplitude, or RMS for energy
    float sum = 0.0;
    for (auto v : d_window)
        sum += d_normalize_energy ? v * v : v;
    factor = sum / (float)d_fftsize;
    if (d_normalize_energy)
        factor = std::sqrt(factor);
    volk_32f_s32f_normalize(d_window.data(), factor, d_fftsize);
}


/**   rx_fft_f     **/

rx_fft_f_sptr make_rx_fft_f(unsigned int fftsize, double audio_rate,
                            int wintype, bool normalize_energy)
{
    return gnuradio::get_initial_sptr(new rx_fft_f (fftsize, audio_rate,
                                                    wintype, normalize_energy));
}

/*! \brief Create receiver FFT object.
 *  \param fftsize The FFT size.
 *  \param wintype The window type (see gr::fft::window::win_type).
 *  \param normalize_energy Normalize window for energy instead of amplitude.
 *
 */
rx_fft_f::rx_fft_f(unsigned int fftsize, double audio_rate,
                   int wintype, bool normalize_energy)
    : gr::sync_block ("rx_fft_f",
          gr::io_signature::make(1, 1, sizeof(float)),
          gr::io_signature::make(0, 0, 0)),
      d_fftsize(clamp_audio_fft_size(fftsize)),
      d_startup_samples(0),
      d_audiorate(audio_rate),
      d_wintype(-1),
      d_normalize_energy(false)
{

    /* create FFT object */
#if GNURADIO_VERSION < 0x030900
    d_fft = new gr::fft::fft_complex(d_fftsize, true);
#else
    d_fft = new gr::fft::fft_complex_fwd(d_fftsize);
#endif

    /* allocate circular buffer */
#if GNURADIO_VERSION < 0x031000
    d_writer = gr::make_buffer(AUDIO_BUFFER_SIZE, sizeof(float));
#else
    d_writer = gr::make_buffer(AUDIO_BUFFER_SIZE, sizeof(float), 1, 1);
#endif
    d_reader = gr::buffer_add_reader(d_writer, 0);

    memset(d_writer->write_pointer(), 0, sizeof(float) * d_fftsize);
    d_writer->update_write_pointer(d_fftsize);

    /* create FFT window */
    set_window_type(wintype, normalize_energy);
}

rx_fft_f::~rx_fft_f()
{
    delete d_fft;
}

/*! \brief Audio FFT work method.
 *  \param noutput_items
 *  \param input_items
 *  \param output_items
 *
 * This method does nothing except throwing the incoming samples into the
 * circular buffer.
 * FFT is only executed when the GUI asks for new FFT data via get_fft_data().
 */
int rx_fft_f::work(int noutput_items,
                   gr_vector_const_void_star &input_items,
                   gr_vector_void_star &output_items)
{
    const float *in = (const float*)input_items[0];
    (void) output_items;

    /* just throw new samples into the buffer */
    int items_to_copy = std::min(noutput_items, (int)d_writer->bufsize());
    if (items_to_copy < noutput_items)
        in += (noutput_items - items_to_copy);

    {
        std::lock_guard<std::mutex> lock(d_in_mutex);

        if (d_writer->space_available() < items_to_copy)
            d_reader->update_read_pointer(items_to_copy - d_writer->space_available());
        memcpy(d_writer->write_pointer(), in, sizeof(float) * items_to_copy);
        d_writer->update_write_pointer(items_to_copy);

        if (d_startup_samples < d_writer->bufsize())
            d_startup_samples += items_to_copy;
    }

    return noutput_items;
}

/*! \brief Get FFT data.
 *  \param fftPoints Buffer to copy FFT data
 *
 * Advance to the newest complete audio window using sample availability, not
 * elapsed wall time. Do not execute a duplicate FFT when no new samples have
 * arrived.
 */
int rx_fft_f::get_fft_data(float* fftPoints)
{
    {
        std::lock_guard<std::mutex> lock(d_in_mutex);

        const int advance = (int)d_reader->items_available() - (int)d_fftsize;
        if (advance <= 0)
            return -1;

        d_reader->update_read_pointer(advance);

        if (d_startup_samples < d_fftsize)
            return -1;

        apply_window(d_fftsize);
    }

    /* compute FFT */
    d_fft->execute();

    const std::complex<float> *fftOut = d_fft->get_outbuf();

    // Shifted mag^2(FFT)
    for (unsigned int i = 0; i < d_fftsize/2; ++i)
        fftPoints[i] = static_cast<float>(std::norm(fftOut[i + d_fftsize/2]));
    for (unsigned int i = d_fftsize/2; i < d_fftsize; ++i)
        fftPoints[i] = static_cast<float>(std::norm(fftOut[i - d_fftsize/2]));

    return 0;
}

/*! \brief Compute FFT on the available input data.
 *  \param data_in The data to compute FFT on.
 *  \param size The size of data_in.
 *
 * Note that this function does not lock the mutex since the caller, get_fft_data()
 * has already locked it.
 */
void rx_fft_f::apply_window(unsigned int size)
{
    gr_complex *dst = d_fft->get_inbuf();
    float * p = (float *)d_reader->read_pointer();
    /* apply window, and convert to complex */
    if (d_window.size())
    {
        for (unsigned int i = 0; i < size; i++)
            dst[i] = p[i] * d_window[i];
    }
    else
    {
        for (unsigned int i = 0; i < size; i++)
            dst[i] = p[i];
    }
}


/*! \brief Set new FFT size. */
void rx_fft_f::set_fft_size(unsigned int fftsize)
{
    fftsize = clamp_audio_fft_size(fftsize);

    if (fftsize != d_fftsize)
    {
        d_fftsize = fftsize;

        /* reset FFT object (also reset FFTW plan) */
        delete d_fft;
#if GNURADIO_VERSION < 0x030900
        d_fft = new gr::fft::fft_complex(d_fftsize, true);
#else
        d_fft = new gr::fft::fft_complex_fwd(d_fftsize);
#endif

        update_window();
    }
}

/*! \brief Set new window type. */
void rx_fft_f::set_window_type(int wintype, bool normalize_energy)
{
    if ((wintype < gr::fft::window::WIN_HAMMING) || wintype > gr::fft::window::WIN_FLATTOP)
    {
        wintype = gr::fft::window::WIN_HAMMING;
    }

    if (wintype != d_wintype || normalize_energy != d_normalize_energy)
    {
        d_wintype = wintype;
        d_normalize_energy = normalize_energy;
        update_window();
    }
}

void rx_fft_f::update_window()
{
    float factor;

    d_window.clear();
    d_window = gr::fft::window::build((gr::fft::window::win_type)d_wintype, d_fftsize, 6.76);
    d_window.resize(d_fftsize);

    // Normalize using average of window for amplitude, or RMS for energy
    float sum = 0.0;
    for (auto v : d_window)
        sum += d_normalize_energy ? v * v : v;
    factor = sum / (float)d_fftsize;
    if (d_normalize_energy)
        factor = std::sqrt(factor);
    volk_32f_s32f_normalize(d_window.data(), factor, d_fftsize);
}
