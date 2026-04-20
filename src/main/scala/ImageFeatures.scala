import java.awt.image.BufferedImage
import java.awt.{Graphics2D, RenderingHints}

object ImageFeatures {

  def resize(img: BufferedImage, targetWidth: Int, targetHeight: Int): BufferedImage = {
    val resized = new BufferedImage(targetWidth, targetHeight, BufferedImage.TYPE_INT_RGB)
    val g: Graphics2D = resized.createGraphics()

    g.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR)
    g.setRenderingHint(RenderingHints.KEY_RENDERING, RenderingHints.VALUE_RENDER_QUALITY)
    g.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON)

    g.drawImage(img, 0, 0, targetWidth, targetHeight, null)
    g.dispose()

    resized
  }

  def extract(img: BufferedImage, targetWidth: Int = 224, targetHeight: Int = 224): BufferedImage = {
    val w = img.getWidth
    val h = img.getHeight

    val matrix = Array.tabulate(h, w) { (y, x) =>
      img.getRGB(x, y)
    }

    val blurred = ImageConvolution.convolve(matrix, Kernel.blurKernel)

    val blurredImg = new BufferedImage(w, h, BufferedImage.TYPE_INT_RGB)

    for (y <- 0 until h; x <- 0 until w) {
      blurredImg.setRGB(x, y, blurred(y)(x))
    }

    resize(blurredImg, targetWidth, targetHeight)
  }
}