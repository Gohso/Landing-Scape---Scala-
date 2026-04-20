import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.functions._
import org.apache.spark.sql.types._
import javax.imageio.ImageIO
import java.io.ByteArrayInputStream
import org.apache.spark.sql.Row
import java.awt.image.BufferedImage

object Main extends App {
  val spark = SparkSession.builder
    .appName("Image Processing")
    .master("local[*]")
    .config("spark.sql.legacy.allowUntypedScalaUDF", "true")
    .getOrCreate()

  val trainPath = "archive/Landscape Classification/Landscape Classification/Testing Data"
  val outputPath = "processed_test.parquet"

  val targetWidth = 224
  val targetHeight = 224

  val schema = StructType(Seq(
    StructField("original", BinaryType, nullable = true),
    StructField("original_shape", ArrayType(IntegerType), nullable = true),
    StructField("processed", BinaryType, nullable = true),
    StructField("processed_shape", ArrayType(IntegerType), nullable = true)
  ))

  def bufferedImageToRawRGBBytes(img: BufferedImage): Array[Byte] = {
    val width = img.getWidth
    val height = img.getHeight
    val bytes = new Array[Byte](width * height * 3)

    var i = 0
    for (y <- 0 until height; x <- 0 until width) {
      val rgb = img.getRGB(x, y)

      val r = ((rgb >> 16) & 0xff).toByte
      val g = ((rgb >> 8) & 0xff).toByte
      val b = (rgb & 0xff).toByte

      bytes(i) = r
      bytes(i + 1) = g
      bytes(i + 2) = b
      i += 3
    }

    bytes
  }

  val processUDF = udf((content: Array[Byte]) => {
    val img = ImageIO.read(new ByteArrayInputStream(content))

    if (img == null) {
      null
    } else {
      val processed = ImageFeatures.extract(img, targetWidth, targetHeight)

      val processedBytes = bufferedImageToRawRGBBytes(processed)

      Row(
        content,
        Seq(img.getHeight, img.getWidth, 3),
        processedBytes,
        Seq(targetHeight, targetWidth, 3)
      )
    }
  }, schema)

  val labelUDF = udf((path: String) => {
    val parts = path.replace("\\", "/").split("/")
    parts(parts.length - 2)
  })

  val df = spark.read
    .format("binaryFile")
    .option("recursiveFileLookup", "true")
    .load(trainPath)

  val result = df
    .withColumn("image", processUDF(col("content")))
    .withColumn("label", labelUDF(col("path")))
    .select(
      col("path"),
      col("image.original").alias("original"),
      col("image.original_shape").alias("original_shape"),
      col("image.processed").alias("processed"),
      col("image.processed_shape").alias("processed_shape"),
      col("label")
    )

  result.write.mode("overwrite").parquet(outputPath)

  println("Processing terminé")
  spark.stop()
}