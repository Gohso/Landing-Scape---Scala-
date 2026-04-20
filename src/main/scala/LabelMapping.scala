object LabelMapping {

  val mapping: Map[String, Int] = Map(
    "Coast" -> 0,
    "Desert" -> 1,
    "Forest" -> 2,
    "Glacier" -> 3,
    "Mountain" -> 4
  )

  def fromFolder(name: String): Option[Int] =
    mapping.get(name)
}
