// NegPy's shim around LibRaw: opens, unpacks and processes a raw file the way rawpy's
// RawPy.postprocess() does (same LibRaw version, same parameter handling), with one change:
// on a regular 3-colour Bayer image, the AHD step runs in Rust (negpy_ahd_bayer) instead of
// LibRaw's ahd_interpolate(). LibRaw's own dcraw_process() calls interpolate_bayer_cb in place
// of its demosaic when one is set; everything before and after it is LibRaw's code.

#include "libraw/libraw.h"

#include <string.h>

extern "C"
{
  // Implemented in Rust (src/rawdecode.rs). Returns 0 on success.
  int negpy_ahd_bayer(unsigned short (*image)[4], int width, int height, unsigned filters,
                      const float *cbrt, const float (*xyz_cam)[4]);

  // Mirrors the fields rawpy's apply_params() sets, with rawpy's values for the ones NegPy
  // does not pass (see python/negpy rawdecode wrapper for the defaults).
  struct negpy_raw_params
  {
    int user_qual, half_size, four_color_rgb, dcb_iterations, dcb_enhance_fl, fbdd_noiserd;
    float threshold;
    int med_passes, use_camera_wb, use_auto_wb, has_user_mul;
    float user_mul[4];
    int output_color, output_bps, user_flip, user_black, has_user_cblack, user_cblack[4], user_sat;
    int no_auto_bright, no_auto_scale;
    float auto_bright_thr, adjust_maximum_thr, bright;
    int highlight, exp_correc;
    float exp_shift, exp_preser;
    double gamm0, gamm1, aber0, aber2;
    // 1: run AHD in Rust where it applies. 0: plain LibRaw (to check this build against rawpy).
    int rust_ahd;
  };

  struct negpy_raw_image
  {
    libraw_processed_image_t *img;
    int rust_ahd_used;
  };
}

namespace
{
class NegpyLibRaw : public LibRaw
{
public:
  int rust_ahd_used = 0;
  int rust_failed = 0;

  // Regular Bayer after pre_interpolate() (G2 merged into G): the 2x2 cell repeats on every
  // row pair, holds R, G, B, G with the greens on a diagonal. Rust's AHD reads each pixel's
  // own colour only, which is what LibRaw's code reads on exactly these layouts.
  bool standard_bayer() const
  {
    unsigned f = imgdata.idata.filters;
    if (imgdata.idata.colors != 3 || f != (f & 0xff) * 0x01010101u)
      return false;
    int a = fc(0, 0), b = fc(0, 1), c = fc(1, 0), d = fc(1, 1);
    if (a == 1 && d == 1)
      return (b == 0 && c == 2) || (b == 2 && c == 0);
    if (b == 1 && c == 1)
      return (a == 0 && d == 2) || (a == 2 && d == 0);
    return false;
  }

  // dcraw_process()'s demosaic choice for user_qual 3 with no FBDD (what NegPy uses), with
  // ahd_interpolate() replaced by the Rust port on standard Bayer.
  void interpolate_bayer()
  {
    int real_colors = imgdata.idata.colors;
    int bad_bayer = 0;
    for (int r = 0; r < 4; r++)
      for (int c = 0; c < 8; c++)
      {
        if (COLOR(r, c) + 1 > real_colors)
          real_colors = COLOR(r, c) + 1;
        bad_bayer += (FC(r, c) == FC(r + 1, c));
        bad_bayer += (FC(r, c) == FC(r, c + 1));
      }
    if (imgdata.idata.colors > 3 || real_colors > 3 || bad_bayer)
      vng_interpolate();
    else if (!standard_bayer())
      ahd_interpolate();
    else
    {
      // The first two steps of ahd_interpolate(), then its tile loop in Rust.
      cielab(0, 0);
      border_interpolate(5);
      if (negpy_ahd_bayer(imgdata.image, imgdata.sizes.width, imgdata.sizes.height, imgdata.idata.filters,
                          tls->ahd_data.cbrt, tls->ahd_data.xyz_cam) == 0)
        rust_ahd_used = 1;
      else
        rust_failed = 1;
    }
  }

  static void bayer_cb(void *ctx) { static_cast<NegpyLibRaw *>(ctx)->interpolate_bayer(); }

  void apply(const negpy_raw_params *p)
  {
    libraw_output_params_t &o = imgdata.params;
    o.user_qual = p->user_qual;
    o.half_size = p->half_size;
    o.four_color_rgb = p->four_color_rgb;
    o.dcb_iterations = p->dcb_iterations;
    o.dcb_enhance_fl = p->dcb_enhance_fl;
    o.fbdd_noiserd = p->fbdd_noiserd;
    o.threshold = p->threshold;
    o.med_passes = p->med_passes;
    o.use_camera_wb = p->use_camera_wb;
    o.use_auto_wb = p->use_auto_wb;
    if (p->has_user_mul)
      for (int i = 0; i < 4; i++)
        o.user_mul[i] = p->user_mul[i];
    o.output_color = p->output_color;
    o.output_bps = p->output_bps;
    o.user_flip = p->user_flip;
    o.user_black = p->user_black;
    if (p->has_user_cblack)
      for (int i = 0; i < 4; i++)
        o.user_cblack[i] = p->user_cblack[i];
    o.user_sat = p->user_sat;
    o.no_auto_bright = p->no_auto_bright;
    o.no_auto_scale = p->no_auto_scale;
    o.auto_bright_thr = p->auto_bright_thr;
    o.adjust_maximum_thr = p->adjust_maximum_thr;
    o.bright = p->bright;
    o.highlight = p->highlight;
    o.exp_correc = p->exp_correc;
    o.exp_shift = p->exp_shift;
    o.exp_preser = p->exp_preser;
    o.bad_pixels = NULL;
    o.gamm[0] = p->gamm0;
    o.gamm[1] = p->gamm1;
    o.aber[0] = p->aber0;
    o.aber[2] = p->aber2;
    if (p->rust_ahd && p->user_qual == 3)
      callbacks.interpolate_bayer_cb = &NegpyLibRaw::bayer_cb;
  }

private:
  int fc(int row, int col) const { return imgdata.idata.filters >> (((row << 1 & 14) | (col & 1)) << 1) & 3; }
};
} // namespace

extern "C"
{
  // Returns 0 and fills *out on success; otherwise a LibRaw error code (negative), or 1 if
  // LibRaw reported data errors (rawpy raises LibRawDataError there), or 2 if the Rust AHD
  // failed. On any non-zero result *out holds nothing to free.
  int negpy_raw_decode(const char *path, const negpy_raw_params *params, negpy_raw_image *out)
  {
    out->img = NULL;
    out->rust_ahd_used = 0;
    NegpyLibRaw *raw = new (std::nothrow) NegpyLibRaw();
    if (!raw)
      return LIBRAW_UNSUFFICIENT_MEMORY;
    int rc = raw->open_file(path);
    if (rc == 0)
      rc = raw->unpack();
    if (rc == 0 && raw->error_count() > 0)
      rc = 1;
    if (rc == 0)
    {
      raw->apply(params);
      rc = raw->dcraw_process();
    }
    if (rc == 0 && raw->error_count() > 0)
      rc = 1;
    if (rc == 0 && raw->rust_failed)
      rc = 2;
    if (rc == 0)
    {
      int err = 0;
      out->img = raw->dcraw_make_mem_image(&err);
      rc = err;
      if (rc == 0 && raw->error_count() > 0)
        rc = 1;
      if (rc != 0 && out->img)
      {
        LibRaw::dcraw_clear_mem(out->img);
        out->img = NULL;
      }
    }
    out->rust_ahd_used = raw->rust_ahd_used;
    delete raw;
    return rc;
  }

  void negpy_raw_free(negpy_raw_image *img)
  {
    if (img->img)
      LibRaw::dcraw_clear_mem(img->img);
    img->img = NULL;
  }

  const char *negpy_raw_strerror(int code) { return libraw_strerror(code); }
}
