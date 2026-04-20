import os

base_path = r"archive\Landscape Classification\Testing Data"  # adapte ton chemin

for class_name in os.listdir(base_path):
    class_path = os.path.join(base_path, class_name)

    if os.path.isdir(class_path):
        image_count = len([
            f for f in os.listdir(class_path)
            if os.path.isfile(os.path.join(class_path, f))
        ])

        print(f"{class_name} -> {image_count} images")