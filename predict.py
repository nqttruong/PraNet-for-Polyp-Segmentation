import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
import os
import numpy as np
from collections import OrderedDict
import sys

# --- I. CẤU HÌNH VÀ THIẾT LẬP ---

# 🔴 THÔNG SỐ QUAN TRỌNG: CẦN THAY ĐỔI THEO DỮ LIỆU CỦA BẠN
# Kích thước đầu vào của mô hình (Mô hình PraNet của bạn được train ở 352x352)
MODEL_INPUT_SIZE = (352, 352)
THRESHOLD = 0.5
# Đường dẫn CHÍNH XÁC đến file checkpoint đã lưu
SNAPSHOT_PATH = "/media/truong/01DBB45ECE0C4E00/dl/PraNet/PraNet-19.pth"
# Đường dẫn đến thư mục CHA CHỨA ẢNH TEST MỚI (Base directory containing the sub-folder with images)
# VÍ DỤ: BASE_TEST_DIR_NEW = '/path/to/your/new_test_data/'
BASE_TEST_DIR_NEW = '/media/truong/01DBB45ECE0C4E00/dl/PraNet/images'
OUTPUT_MASK_DIR = '/media/truong/01DBB45ECE0C4E00/dl/PraNet/output'

# Thêm đường dẫn thư mục cha của dự án vào PYTHONPATH để import các module cần thiết
# Điều này là cần thiết để import PraNet và các module tiện ích khác
sys.path.append('/media/truong/01DBB45ECE0C4E00/dl/PraNet/')
try:
    from lib.PraNet_Res2Net import PraNet
except ImportError:
    print("Lỗi: Không thể import PraNet. Đảm bảo file 'lib/PraNet_Res2Net.py' tồn tại.")
    sys.exit(1)


# --- HÀM HỖ TRỢ TẢI VÀ XỬ LÝ DỮ LIỆU ---

def load_pytorch_model(path, device):
    """Tải kiến trúc PraNet và nạp trọng số từ checkpoint."""
    model = PraNet().to(device)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Không tìm thấy file snapshot tại: {path}")

    state_dict = torch.load(path, map_location=device)

    # Xử lý vấn đề DataParallel (nếu có)
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        name = k.replace('module.', '')
        new_state_dict[name] = v

    model.load_state_dict(new_state_dict)
    model.eval() # QUAN TRỌNG: Chế độ đánh giá
    return model

def get_test_files(base_dir):
    """Tìm tất cả ảnh test (jpg/png) trong thư mục con của base_dir."""
    all_files = []

    # Duyệt qua BASE_TEST_DIR_NEW và các thư mục con
    for root, dirs, files in os.walk(base_dir):
        for name in files:
            if name.endswith(('.jpg', '.png', '.jpeg')) and not name.startswith('._'):
                all_files.append(os.path.join(root, name))
        # Nếu đã tìm thấy ảnh, dừng lại và sử dụng thư mục hiện tại làm thư mục chứa ảnh
        if all_files:
            full_test_images_path = root
            original_filenames_only = [os.path.basename(f) for f in all_files]
            return all_files, original_filenames_only, full_test_images_path

    if not all_files:
        print(f"Lỗi: Không tìm thấy ảnh .jpg/.png trong thư mục con của {base_dir}")
        return [], [], ""

    return [], [], ""


# --- HÀM CHÍNH DỰ ĐOÁN VÀ LƯU ---

def predict_masks():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Tải mô hình
    print(f"Đang tải mô hình từ: {SNAPSHOT_PATH}...")
    loaded_model = load_pytorch_model(SNAPSHOT_PATH, device)

    # 2. Chuẩn bị file và đường dẫn test
    all_file_paths, original_filenames_only, FULL_TEST_IMAGES_PATH = get_test_files(BASE_TEST_DIR_NEW)
    num_samples = len(all_file_paths)

    if num_samples == 0:
        print("Không có ảnh để xử lý. Vui lòng kiểm tra lại đường dẫn BASE_TEST_DIR_NEW.")
        return

    os.makedirs(OUTPUT_MASK_DIR, exist_ok=True)
    print(f"✅ Bắt đầu xử lý và tạo {num_samples} Predicted Masks...")

    # 3. Định nghĩa Transforms (tiền xử lý)
    transform_test = transforms.Compose([
        transforms.Resize(MODEL_INPUT_SIZE),
        transforms.ToTensor(),
        # Thêm Normalization nếu cần thiết (phụ thuộc vào training)
    ])

    # 4. Vòng lặp dự đoán (INFERENCE LOOP)
    with torch.no_grad():
        for i in tqdm(range(num_samples)):
            original_filename = original_filenames_only[i]
            img_path = all_file_paths[i]

            try:
                # 4.1. Đọc Ảnh Gốc và Tiền xử lý
                original_img = Image.open(img_path).convert('RGB')
                original_size = original_img.size # (width, height)

                input_tensor = transform_test(original_img).unsqueeze(0).to(device) # [1, C, H, W]

                # 4.2. Dự đoán (Lấy lateral_map_2)
                _, _, _, prediction_logits = loaded_model(input_tensor)

                # Áp dụng Sigmoid và Binarize
                prediction_sigmoid = torch.sigmoid(prediction_logits)

                # Chuyển về numpy array binary (0 hoặc 1), loại bỏ batch và channel (squeeze)
                # Kích thước: [H, W]
                binary_prediction = (prediction_sigmoid > THRESHOLD).float().squeeze().cpu().numpy()

                # 4.3. Resize Ngược Mask về Kích thước Ảnh Gốc
                mask_array_255 = binary_prediction * 255

                mask_image_small = Image.fromarray(mask_array_255.astype(np.uint8), mode='L')

                # Sử dụng NEAREST để giữ tính nhị phân của mask
                final_mask_image = mask_image_small.resize(original_size, resample=Image.NEAREST)

                # 4.4. Lưu Mask PNG
                mask_filename = original_filename.rsplit('.', 1)[0] + '.png'
                mask_path = os.path.join(OUTPUT_MASK_DIR, mask_filename)
                final_mask_image.save(mask_path)

            except Exception as e:
                print(f"⚠️ Lỗi xử lý {original_filename}: {e}. Bỏ qua.")


        print("\n✅ Hoàn tất tạo tất cả Predicted Masks.")
        print(f"Masks đã được lưu trong thư mục: {OUTPUT_MASK_DIR}")

if __name__ == '__main__':
    predict_masks()