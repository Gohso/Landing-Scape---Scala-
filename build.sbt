ThisBuild / version := "0.1.0-SNAPSHOT"
ThisBuild / scalaVersion := "2.12.18"

val sparkVersion = "3.5.0"
val javafxVersion = "17.0.10"

lazy val osName = System.getProperty("os.name").toLowerCase
lazy val platform =
  if (osName.contains("win")) "win"
  else if (osName.contains("mac")) "mac"
  else "linux"

lazy val root = (project in file("."))
  .settings(
    name := "Spark Scala",
    Compile / run / mainClass := Some("fr.esgi.projet.AppUI"),
    libraryDependencies ++= Seq(
      "org.apache.spark" %% "spark-sql" % sparkVersion,
      "org.apache.parquet" % "parquet-hadoop" % "1.13.1",
      "org.apache.hadoop" % "hadoop-common" % "3.3.4",

      // ScalaFX compatible Scala 2.12
      "org.scalafx" %% "scalafx" % "16.0.0-R25",

      "org.openjfx" % "javafx-base" % javafxVersion classifier platform,
      "org.openjfx" % "javafx-controls" % javafxVersion classifier platform,
      "org.openjfx" % "javafx-fxml" % javafxVersion classifier platform,
      "org.openjfx" % "javafx-graphics" % javafxVersion classifier platform,
      "org.openjfx" % "javafx-swing" % javafxVersion classifier platform
    )
  )