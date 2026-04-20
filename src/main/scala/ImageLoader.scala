import java.io.File
import javax.imageio.ImageIO
import java.awt.image.BufferedImage

object ImageLoader {
  def load(path: String): Either[String, BufferedImage] =
    try {
      Right(ImageIO.read(new File(path)))
    } catch {
      case _: Exception => Left(s"Impossible de lire l'image: $path")
    }
}
