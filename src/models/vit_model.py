from transformers import (
    ViTForImageClassification
)

def build_vit(
    num_classes=23
):

    model = ViTForImageClassification.from_pretrained(
        "google/vit-base-patch16-224",
        num_labels=num_classes,
        ignore_mismatched_sizes=True
    )

    return model
