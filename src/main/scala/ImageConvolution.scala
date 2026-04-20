object ImageConvolution {

  def convolve(img: Array[Array[Int]], kernel: Array[Array[Int]]): Array[Array[Int]] = {

    val h = img.length
    val w = img(0).length
    val kh = kernel.length
    val kw = kernel(0).length

    val offsetY = kh / 2
    val offsetX = kw / 2

    val kernelSum = kernel.flatten.sum

    Array.tabulate(h, w) { (y, x) =>
      var sumR, sumG, sumB = 0

      for (ky <- 0 until kh; kx <- 0 until kw) {
        val iy = y + ky - offsetY
        val ix = x + kx - offsetX

        if (iy >= 0 && iy < h && ix >= 0 && ix < w) {
          val rgb = img(iy)(ix)

          val r = (rgb >> 16) & 0xff
          val g = (rgb >> 8) & 0xff
          val b = rgb & 0xff

          val k = kernel(ky)(kx)

          sumR += r * k
          sumG += g * k
          sumB += b * k
        }
      }

      val r = Math.min(255, Math.max(0, sumR / kernelSum))
      val g = Math.min(255, Math.max(0, sumG / kernelSum))
      val b = Math.min(255, Math.max(0, sumB / kernelSum))

      (0xff << 24) | (r << 16) | (g << 8) | b
    }
  }
}