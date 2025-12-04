import os

image_root = "/media/truong/01DBB45ECE0C4E00/dl/PraNet/train/images"
gt_root = "/media/truong/01DBB45ECE0C4E00/dl/PraNet/train/masks"

images = [os.path.splitext(f)[0] for f in os.listdir(image_root) if f.endswith('.jpg')]
masks = [os.path.splitext(f)[0] for f in os.listdir(gt_root) if f.endswith('.jpg')]

images_set = set(images)
masks_set = set(masks)

missing_masks = images_set - masks_set
missing_images = masks_set - images_set

print(f"Tổng ảnh: {len(images)}, tổng mask: {len(masks)}")
print(f"❌ Ảnh không có mask: {len(missing_masks)}")
print(f"❌ Mask không có ảnh: {len(missing_images)}")

if missing_masks:
    print("\nDanh sách ảnh không có mask:")
    for f in sorted(list(missing_masks))[:10]:
        print(" ", f + ".jpg")

if missing_images:
    print("\nDanh sách mask không có ảnh:")
    for f in sorted(list(missing_images))[:10]:
        print(" ", f + ".png")
