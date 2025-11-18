"""
Module chuyển đổi PDF scan thành Text và DOC cho tiếng Việt
Sử dụng Tesseract OCR với độ chính xác cao
"""

import os
import sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import pytesseract
import pdf2image
from docx import Document
from docx.shared import Inches
import logging

# Tự động cấu hình môi trường
def setup_environment():
    """Thiết lập môi trường tự động"""
    import glob
    
    # Tìm Poppler
    poppler_patterns = [
        r"D:\Release-*\poppler-*\Library\bin",
        r"C:\poppler-*\Library\bin", 
        r"C:\Program Files\poppler-*\Library\bin"
    ]
    
    poppler_path = None
    for pattern in poppler_patterns:
        matches = glob.glob(pattern)
        for path in matches:
            if os.path.exists(os.path.join(path, "pdftoppm.exe")):
                poppler_path = path
                os.environ["PATH"] += os.pathsep + path
                break
        if poppler_path:
            break
    
    # Tìm Tesseract
    tesseract_paths = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"
    ]
    
    tesseract_path = None
    for path in tesseract_paths:
        if os.path.exists(path):
            tesseract_path = path
            break
    
    return poppler_path, tesseract_path

POPPLER_PATH, TESSERACT_PATH = setup_environment()

# Cấu hình logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class PDFToTextConverter:
    def __init__(self, tesseract_path=None):
        """
        Khởi tạo converter
        
        Args:
            tesseract_path (str): Đường dẫn đến tesseract.exe (Windows)
        """
        # Cấu hình đường dẫn Tesseract cho Windows
        if tesseract_path:
            pytesseract.pytesseract.tesseract_cmd = tesseract_path
        elif TESSERACT_PATH and os.path.exists(TESSERACT_PATH):
            pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH
        else:
            # Đường dẫn mặc định trên Windows
            pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
        
        # Thiết lập TESSDATA_PREFIX để sử dụng file local
        current_dir = Path(__file__).parent
        tessdata_path = current_dir / "tessdata"
        if tessdata_path.exists():
            os.environ['TESSDATA_PREFIX'] = str(tessdata_path)
        
        # Cấu hình OCR cho tiếng Việt
        self.ocr_config = '--oem 3 --psm 6 -l vie'
        
    def preprocess_image(self, image, is_direct_image=False, remove_watermark=True):
        """
        Tiền xử lý ảnh để cải thiện độ chính xác OCR, bao gồm loại bỏ dấu mộc
        
        Args:
            image: PIL Image hoặc numpy array
            is_direct_image: True nếu là ảnh trực tiếp (không phải từ PDF)
            remove_watermark: True để loại bỏ dấu mộc/watermark
            
        Returns:
            numpy array: Ảnh đã được xử lý
        """
        # Chuyển PIL Image sang numpy array nếu cần
        if isinstance(image, Image.Image):
            image = np.array(image)
        
        # XỬ LÝ MÀU ĐƠN GIẢN (Ý tưởng của user): CHỈ GIỮ ĐEN-TRẮNG
        if remove_watermark and len(image.shape) == 3:
            logger.info("Áp dụng simple color removal - chỉ giữ đen trắng")
            image = self._simple_remove_colors(image)
        
        # Chuyển sang grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        # KHÔNG cần xử lý thêm nếu đã xử lý màu
        # if remove_watermark:
        #     gray = self._remove_watermark(gray)
        
        # Xử lý đặc biệt cho ảnh trực tiếp
        if is_direct_image:
            # Resize ảnh nếu quá nhỏ hoặc quá lớn
            height, width = gray.shape
            if height < 300 or width < 300:
                # Phóng to ảnh nhỏ
                scale = max(300/height, 300/width, 2.0)
                new_width = int(width * scale)
                new_height = int(height * scale)
                gray = cv2.resize(gray, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
            elif height > 3000 or width > 3000:
                # Thu nhỏ ảnh quá lớn
                scale = min(3000/height, 3000/width)
                new_width = int(width * scale)
                new_height = int(height * scale)
                gray = cv2.resize(gray, (new_width, new_height), interpolation=cv2.INTER_AREA)
        
        # Khử nhiễu mạnh hơn cho ảnh trực tiếp
        if is_direct_image:
            # Gaussian blur để làm mượt
            gray = cv2.GaussianBlur(gray, (3, 3), 0)
            # Non-local means denoising
            gray = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
        else:
            # Khử nhiễu nhẹ cho PDF
            gray = cv2.medianBlur(gray, 3)
        
        # Cải thiện độ tương phản
        clahe = cv2.createCLAHE(clipLimit=3.0 if is_direct_image else 2.0, 
                               tileGridSize=(8,8))
        enhanced = clahe.apply(gray)
        
        # Sharpening cho ảnh trực tiếp
        if is_direct_image:
            kernel_sharpen = np.array([[-1,-1,-1],
                                     [-1, 9,-1],
                                     [-1,-1,-1]])
            enhanced = cv2.filter2D(enhanced, -1, kernel_sharpen)
        
        # Thresholding thông minh
        if is_direct_image:
            # Thử nhiều phương pháp threshold và chọn tốt nhất
            thresh_methods = [
                cv2.THRESH_BINARY + cv2.THRESH_OTSU,
                cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
            ]
            
            best_thresh = None
            best_score = 0
            
            for method in thresh_methods:
                _, thresh = cv2.threshold(enhanced, 0, 255, method)
                # Đánh giá chất lượng threshold bằng cách đếm contours
                contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                score = len([c for c in contours if cv2.contourArea(c) > 20])
                
                if score > best_score:
                    best_score = score
                    best_thresh = thresh
            
            if best_thresh is not None:
                thresh = best_thresh
            else:
                _, thresh = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        else:
            _, thresh = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Morphological operations
        if is_direct_image:
            # Làm sạch mạnh hơn cho ảnh trực tiếp
            kernel_close = np.ones((2,2), np.uint8)
            thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel_close)
            
            kernel_open = np.ones((1,1), np.uint8)
            thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel_open)
        else:
            # Làm sạch nhẹ cho PDF
            kernel = np.ones((1,1), np.uint8)
            thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        
        return thresh
    
    def pdf_to_images(self, pdf_path, dpi=300):
        """
        Chuyển đổi PDF thành danh sách ảnh
        
        Args:
            pdf_path (str): Đường dẫn file PDF
            dpi (int): Độ phân giải (300 DPI cho chất lượng cao)
            
        Returns:
            list: Danh sách ảnh PIL
        """
        try:
            logger.info(f"Đang chuyển đổi PDF thành ảnh: {pdf_path}")
            
            # Cấu hình Poppler path nếu cần
            poppler_path = None
            if POPPLER_PATH and os.path.exists(POPPLER_PATH):
                poppler_path = POPPLER_PATH
            
            images = pdf2image.convert_from_path(
                pdf_path, 
                dpi=dpi,
                fmt='PNG',
                thread_count=4,  # Sử dụng đa luồng để tăng tốc
                poppler_path=poppler_path  # Chỉ định đường dẫn Poppler
            )
            logger.info(f"Đã chuyển đổi {len(images)} trang")
            return images
        except Exception as e:
            logger.error(f"Lỗi khi chuyển đổi PDF: {e}")
            return []
    
    def image_to_text(self, image, is_direct_image=False):
        """
        Chuyển đổi ảnh thành text sử dụng OCR
        
        Args:
            image: PIL Image
            is_direct_image: True nếu là ảnh trực tiếp (không phải từ PDF)
            
        Returns:
            str: Text được nhận dạng
        """
        try:
            # Tiền xử lý ảnh với watermark removal cho ảnh trực tiếp
            remove_watermark = is_direct_image  # Chỉ apply cho ảnh trực tiếp
            processed_image = self.preprocess_image(image, is_direct_image, remove_watermark)
            
            # Cấu hình OCR khác nhau cho ảnh trực tiếp
            if is_direct_image:
                # Thử nhiều PSM (Page Segmentation Mode) cho ảnh trực tiếp
                ocr_configs = [
                    '--oem 3 --psm 6 -l vie',  # Uniform text block
                    '--oem 3 --psm 3 -l vie',  # Fully automatic page segmentation
                    '--oem 3 --psm 4 -l vie',  # Single column of text
                    '--oem 3 --psm 8 -l vie',  # Single word
                    '--oem 3 --psm 1 -l vie'   # Automatic page segmentation with OSD
                ]
                
                best_text = ""
                best_confidence = 0
                
                for config in ocr_configs:
                    try:
                        # OCR với config này
                        text = pytesseract.image_to_string(
                            processed_image, 
                            config=config,
                            lang='vie'
                        )
                        
                        # Đánh giá chất lượng text
                        confidence = self.evaluate_text_quality(text)
                        
                        if confidence > best_confidence:
                            best_confidence = confidence
                            best_text = text
                    except:
                        continue
                
                if best_text:
                    text = best_text
                else:
                    # Fallback
                    text = pytesseract.image_to_string(
                        processed_image, 
                        config=self.ocr_config,
                        lang='vie'
                    )
            else:
                # OCR thông thường cho PDF
                text = pytesseract.image_to_string(
                    processed_image, 
                    config=self.ocr_config,
                    lang='vie'
                )
            
            # Làm sạch text
            text = self.clean_text(text)
            return text
            
        except Exception as e:
            logger.error(f"Lỗi OCR: {e}")
            return ""
    
    def evaluate_text_quality(self, text):
        """
        Đánh giá chất lượng text từ OCR
        
        Args:
            text (str): Text cần đánh giá
            
        Returns:
            float: Điểm chất lượng (0-100)
        """
        if not text or not text.strip():
            return 0
        
        score = 0
        
        # Điểm cơ bản cho độ dài
        score += min(len(text.strip()) / 10, 20)
        
        # Điểm cho tỷ lệ ký tự hợp lệ
        valid_chars = sum(1 for c in text if c.isalnum() or c in ' .,!?;:-()[]{}')
        if len(text) > 0:
            score += (valid_chars / len(text)) * 30
        
        # Điểm cho từ tiếng Việt
        vietnamese_chars = 'àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ'
        vietnamese_count = sum(1 for c in text.lower() if c in vietnamese_chars)
        score += min(vietnamese_count / 5, 20)
        
        # Điểm cho cấu trúc câu
        sentences = text.count('.') + text.count('!') + text.count('?')
        score += min(sentences * 5, 15)
        
        # Trừ điểm cho ký tự lạ
        weird_chars = sum(1 for c in text if ord(c) > 65535 or c in '###@@@***')
        score -= weird_chars * 2
        
        return max(0, min(100, score))
    
    def _remove_watermark(self, gray_image):
        """
        Loại bỏ dấu mộc/watermark từ ảnh grayscale (VERSION 2.1 - Conservative)
        
        Args:
            gray_image: Ảnh grayscale numpy array
            
        Returns:
            numpy array: Ảnh đã loại bỏ dấu mộc
        """
        try:
            logger.info("Bắt đầu loại bỏ dấu mộc - Version 2.1 Conservative")
            
            # 1. Chỉ áp dụng selective watermark removal
            cleaned = gray_image.copy()
            
            # 2. CONSERVATIVE: Chỉ loại bỏ dấu mộc rõ ràng, không động đến text
            cleaned = self._selective_watermark_removal(cleaned)
            
            # 3. Gentle enhancement (không làm mất text)
            cleaned = self._gentle_enhancement(cleaned)
            
            logger.info("Hoàn thành loại bỏ dấu mộc conservative")
            return cleaned
            
        except Exception as e:
            logger.warning(f"Không thể loại bỏ dấu mộc: {e}")
            return gray_image
    
    def _create_watermark_mask(self, gray_image):
        """
        Tạo mask để detect vùng dấu mộc
        
        Args:
            gray_image: Ảnh grayscale
            
        Returns:
            numpy array: Binary mask của dấu mộc
        """
        try:
            # 1. Phân tích các vùng có độ sáng trung gian (dấu mộc thường ở đây)
            # Dấu mộc thường có giá trị pixel 80-180 (giữa text đen và background trắng)
            
            # Tạo mask cho vùng trung gian
            mid_mask = cv2.inRange(gray_image, 80, 180)
            
            # 2. Loại bỏ noise nhỏ
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            mid_mask = cv2.morphologyEx(mid_mask, cv2.MORPH_OPEN, kernel)
            
            # 3. Detect edges để tìm contour của dấu mộc
            edges = cv2.Canny(gray_image, 50, 150)
            
            # 4. Tìm contours trong vùng trung gian
            contours, _ = cv2.findContours(mid_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # 5. Filter contours dựa trên size và shape
            watermark_mask = np.zeros_like(gray_image, dtype=np.uint8)
            
            for contour in contours:
                area = cv2.contourArea(contour)
                # Dấu mộc thường có area từ 500-50000 pixels
                if 500 < area < 50000:
                    # Kiểm tra aspect ratio
                    x, y, w, h = cv2.boundingRect(contour)
                    aspect_ratio = w / h if h > 0 else 0
                    
                    # Dấu mộc thường có aspect ratio gần vuông hoặc chữ nhật
                    if 0.3 < aspect_ratio < 3.0:
                        # Kiểm tra độ solid của contour
                        hull = cv2.convexHull(contour)
                        hull_area = cv2.contourArea(hull)
                        solidity = area / hull_area if hull_area > 0 else 0
                        
                        # Dấu mộc thường có độ solid cao (ít lỗ hổng)
                        if solidity > 0.3:
                            cv2.drawContours(watermark_mask, [contour], -1, 255, -1)
            
            # 6. Dilate mask để cover toàn bộ vùng dấu mộc
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            watermark_mask = cv2.dilate(watermark_mask, kernel, iterations=2)
            
            return watermark_mask
            
        except Exception as e:
            logger.warning(f"Không thể tạo watermark mask: {e}")
            return None
    
    def _enhance_text_contrast(self, image):
        """
        Tăng cường contrast cho text sau khi loại bỏ dấu mộc
        
        Args:
            image: Ảnh grayscale
            
        Returns:
            numpy array: Ảnh đã tăng cường contrast
        """
        try:
            # 1. Adaptive histogram equalization
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(image)
            
            # 2. Gamma correction để làm rõ text
            gamma = 1.2
            enhanced = np.power(enhanced / 255.0, gamma) * 255.0
            enhanced = enhanced.astype(np.uint8)
            
            # 3. Unsharp masking để làm sắc nét text
            gaussian = cv2.GaussianBlur(enhanced, (3, 3), 0)
            enhanced = cv2.addWeighted(enhanced, 1.5, gaussian, -0.5, 0)
            
            return enhanced
            
        except Exception as e:
            logger.warning(f"Không thể tăng cường contrast: {e}")
            return image
    
    def _remove_colored_watermark(self, gray_image):
        """
        Loại bỏ dấu mộc dựa trên màu sắc (cho dấu mộc màu xanh/đỏ)
        """
        try:
            # 1. Tìm vùng có màu khác biệt (dấu mộc thường có màu riêng)
            # Sử dụng adaptive threshold để tách vùng màu
            
            # Làm mờ để giảm noise
            blurred = cv2.GaussianBlur(gray_image, (3, 3), 0)
            
            # Tạo nhiều ngưỡng để catch các loại dấu mộc khác nhau
            masks = []
            
            # Dấu mộc xanh (thường có giá trị 80-140)
            mask_blue = cv2.inRange(blurred, 80, 140)
            masks.append(mask_blue)
            
            # Dấu mộc đỏ (thường có giá trị 60-120) 
            mask_red = cv2.inRange(blurred, 60, 120)
            masks.append(mask_red)
            
            # Dấu mộc nhạt (120-180)
            mask_light = cv2.inRange(blurred, 120, 180)
            masks.append(mask_light)
            
            # Combine các masks
            combined_mask = np.zeros_like(gray_image, dtype=np.uint8)
            for mask in masks:
                combined_mask = cv2.bitwise_or(combined_mask, mask)
            
            # Morphological operations để clean mask
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)
            combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)
            
            # Inpainting
            if np.any(combined_mask):
                result = cv2.inpaint(gray_image, combined_mask, 5, cv2.INPAINT_TELEA)
                return result
            
            return gray_image
            
        except Exception as e:
            logger.warning(f"Lỗi colored watermark removal: {e}")
            return gray_image
    
    def _remove_pattern_watermark(self, gray_image):
        """
        Loại bỏ dấu mộc dựa trên pattern (hình dạng đặc trưng)
        """
        try:
            # 1. Edge detection để tìm contour dấu mộc
            edges = cv2.Canny(gray_image, 50, 150)
            
            # 2. Tìm contours
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # 3. Tạo mask cho các contour có đặc điểm của dấu mộc
            mask = np.zeros_like(gray_image, dtype=np.uint8)
            
            for contour in contours:
                area = cv2.contourArea(contour)
                
                # Dấu mộc thường có area vừa phải
                if 300 < area < 30000:
                    # Kiểm tra aspect ratio
                    x, y, w, h = cv2.boundingRect(contour)
                    aspect_ratio = w / h if h > 0 else 0
                    
                    # Dấu mộc thường gần vuông hoặc chữ nhật
                    if 0.2 < aspect_ratio < 5.0:
                        # Kiểm tra độ compact (roundness)
                        perimeter = cv2.arcLength(contour, True)
                        if perimeter > 0:
                            circularity = 4 * np.pi * area / (perimeter * perimeter)
                            
                            # Dấu tròn/oval hoặc chữ nhật
                            if circularity > 0.1:  # Lowered threshold
                                cv2.drawContours(mask, [contour], -1, 255, -1)
            
            # Dilate mask để cover hết vùng dấu mộc
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            mask = cv2.dilate(mask, kernel, iterations=2)
            
            # Inpainting
            if np.any(mask):
                result = cv2.inpaint(gray_image, mask, 7, cv2.INPAINT_NS)
                return result
            
            return gray_image
            
        except Exception as e:
            logger.warning(f"Lỗi pattern watermark removal: {e}")
            return gray_image
    
    def _remove_frequency_watermark(self, gray_image):
        """
        Loại bỏ dấu mộc bằng frequency domain filtering
        """
        try:
            # 1. FFT transformation
            f_transform = np.fft.fft2(gray_image)
            f_shift = np.fft.fftshift(f_transform)
            
            # 2. Tạo high-pass filter để loại bỏ low-frequency noise (dấu mộc)
            rows, cols = gray_image.shape
            crow, ccol = rows // 2, cols // 2
            
            # Tạo mask high-pass
            mask = np.ones((rows, cols), np.uint8)
            r = 30  # Radius của low-pass filter
            center = [crow, ccol]
            x, y = np.ogrid[:rows, :cols]
            mask_area = (x - center[0]) ** 2 + (y - center[1]) ** 2 <= r*r
            mask[mask_area] = 0
            
            # 3. Apply filter
            f_shift_filtered = f_shift * mask
            
            # 4. Inverse FFT
            f_ishift = np.fft.ifftshift(f_shift_filtered)
            img_back = np.fft.ifft2(f_ishift)
            img_back = np.real(img_back)
            
            # Normalize
            img_back = np.uint8(np.clip(img_back, 0, 255))
            
            return img_back
            
        except Exception as e:
            logger.warning(f"Lỗi frequency watermark removal: {e}")
            return gray_image
    
    def _restore_text_areas(self, processed_image, original_image):
        """
        Khôi phục vùng text bị mất trong quá trình loại bỏ dấu mộc
        """
        try:
            # 1. Tìm vùng text chính trong ảnh gốc
            # Sử dụng gradient để detect text edges
            grad_x = cv2.Sobel(original_image, cv2.CV_64F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(original_image, cv2.CV_64F, 0, 1, ksize=3)
            gradient = np.sqrt(grad_x**2 + grad_y**2)
            
            # Normalize gradient
            gradient = np.uint8(255 * gradient / np.max(gradient))
            
            # Threshold để tìm text areas
            _, text_mask = cv2.threshold(gradient, 30, 255, cv2.THRESH_BINARY)
            
            # Morphological operations để clean text mask
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1))
            text_mask = cv2.morphologyEx(text_mask, cv2.MORPH_CLOSE, kernel)
            
            # 2. Preserve text areas từ ảnh gốc
            # Chỉ giữ lại vùng text có contrast cao
            text_areas = cv2.bitwise_and(original_image, original_image, mask=text_mask)
            
            # 3. Combine với processed image
            result = processed_image.copy()
            
            # Blend text areas back
            alpha = 0.7  # Weight cho processed image
            beta = 0.3   # Weight cho original text
            
            # Chỉ blend ở vùng có text
            text_indices = text_mask > 0
            result[text_indices] = (alpha * processed_image[text_indices] + 
                                  beta * original_image[text_indices]).astype(np.uint8)
            
            return result
            
        except Exception as e:
            logger.warning(f"Lỗi text restoration: {e}")
            return processed_image
    
    def _selective_watermark_removal(self, gray_image):
        """
        Loại bỏ dấu mộc bằng cách CHỈ GIỮ LẠI ĐEN VÀ TRẮNG (Ý tưởng của user)
        """
        try:
            logger.info("Áp dụng phương pháp chỉ giữ đen-trắng để loại bỏ dấu mộc màu")
            
            # Bước 1: Tạo binary mask cho text đen thật
            # Text thực sự thường rất đen (< 80)
            text_mask = gray_image < 80  # Text đen
            
            # Bước 2: Tạo binary mask cho background trắng 
            # Background thật thường rất trắng (> 200)
            bg_mask = gray_image > 200   # Background trắng
            
            # Bước 3: Vùng "xám" (80-200) có thể là dấu mộc màu
            watermark_area = (gray_image >= 80) & (gray_image <= 200)
            
            # Bước 4: Trong vùng xám, phân biệt text và dấu mộc
            # Sử dụng morphological operations để tìm text structure
            kernel_text = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1))  # Horizontal cho text
            
            # Tìm vùng có cấu trúc text (horizontal strokes)
            text_structure = cv2.morphologyEx(watermark_area.astype(np.uint8) * 255, 
                                            cv2.MORPH_CLOSE, kernel_text)
            
            # Những vùng có cấu trúc text được giữ lại
            probable_text = text_structure > 0
            
            # Bước 5: Tạo ảnh kết quả chỉ có đen và trắng
            result = np.ones_like(gray_image) * 255  # Bắt đầu với background trắng
            
            # Giữ lại text đen thật
            result[text_mask] = gray_image[text_mask]
            
            # Giữ lại text trong vùng xám (nhưng làm đen hơn)
            result[probable_text] = np.minimum(gray_image[probable_text], 50)  # Làm đen hơn
            
            # Bước 6: Làm sạch và tăng cường
            # Làm mượt chuyển tiếp
            result = cv2.medianBlur(result, 3)
            
            # Tăng contrast để rõ ràng hơn giữa đen và trắng
            result = cv2.threshold(result, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
            
            logger.info("Hoàn thành loại bỏ màu, chỉ giữ đen-trắng")
            return result
            
        except Exception as e:
            logger.warning(f"Lỗi black-white only removal: {e}")
            return gray_image
    
    def _gentle_enhancement(self, gray_image):
        """
        Enhancement nhẹ nhàng không làm mất text
        """
        try:
            # 1. Gentle contrast enhancement
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray_image)
            
            # 2. Slight sharpening - rất nhẹ
            kernel_sharpen = np.array([[0, -0.5, 0],
                                     [-0.5, 3, -0.5],
                                     [0, -0.5, 0]])
            sharpened = cv2.filter2D(enhanced, -1, kernel_sharpen)
            
            # 3. Blend với ảnh gốc
            result = cv2.addWeighted(enhanced, 0.8, sharpened, 0.2, 0)
            
            return result
            
        except Exception as e:
            logger.warning(f"Lỗi gentle enhancement: {e}")
            return gray_image
    
    def _remove_color_watermark_from_rgb(self, rgb_image):
        """
        Loại bỏ dấu mộc màu từ ảnh RGB - CHỈ GIỮ ĐỎ VÀ TRẮNG (Ý tưởng user)
        """
        try:
            logger.info("Xử lý RGB để loại bỏ dấu mộc màu - chỉ giữ đen trắng")
            
            # Tách các kênh màu
            r, g, b = rgb_image[:,:,0], rgb_image[:,:,1], rgb_image[:,:,2]
            
            # 1. Phát hiện text đen: LIBERAL hơn để không mất text
            is_black_text = ((r < 120) & (g < 120) & (b < 120) & 
                           (np.abs(r.astype(int) - g.astype(int)) < 50) &
                           (np.abs(g.astype(int) - b.astype(int)) < 50) &
                           (np.abs(r.astype(int) - b.astype(int)) < 50))
            
            # 2. Phát hiện background trắng: LIBERAL hơn
            is_white_bg = ((r > 180) & (g > 180) & (b > 180) &
                          (np.abs(r.astype(int) - g.astype(int)) < 60) &
                          (np.abs(g.astype(int) - b.astype(int)) < 60) &
                          (np.abs(r.astype(int) - b.astype(int)) < 60))
            
            # 3. Phát hiện dấu mộc màu: CHỈ TARGET màu rất rõ ràng
            # Dấu mộc xanh: phải có sự khác biệt lớn
            is_blue_stamp = ((g > r + 50) & (g > b + 30)) | ((b > r + 50) & (b > g + 30))
            
            # Dấu mộc đỏ: phải có sự khác biệt lớn
            is_red_stamp = (r > g + 50) & (r > b + 50)
            
            # CHỈ loại bỏ dấu mộc có màu rất rõ ràng
            is_colored_stamp = is_blue_stamp | is_red_stamp
            
            # 4. Vùng xám có thể là text hoặc dấu mộc nhạt
            is_gray_area = ~(is_black_text | is_white_bg | is_colored_stamp)
            
            # Trong vùng xám, tìm text bằng cách phân tích cấu trúc
            gray_for_analysis = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
            
            # Tìm edges mạnh (có thể là text)
            edges = cv2.Canny(gray_for_analysis, 50, 150)
            
            # Dilate edges để tạo vùng text
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            text_regions = cv2.dilate(edges, kernel, iterations=1)
            
            # Vùng xám có edges mạnh được coi là text
            is_gray_text = is_gray_area & (text_regions > 0)
            
            # 5. Tạo ảnh kết quả - CONSERVATIVE APPROACH
            result = rgb_image.copy()  # Bắt đầu với ảnh gốc
            
            # CHỈ thay đổi dấu mộc màu rõ ràng -> background
            result[is_colored_stamp] = 255
            
            # Tăng cường text đen (làm đen hơn một chút)
            text_enhance_mask = is_black_text | is_gray_text
            result[text_enhance_mask] = np.minimum(rgb_image[text_enhance_mask] * 0.8, 255).astype(np.uint8)
            
            logger.info("Hoàn thành loại bỏ màu từ RGB")
            return result
            
        except Exception as e:
            logger.warning(f"Lỗi RGB color removal: {e}")
            return rgb_image
    
    def _simple_remove_colors(self, rgb_image):
        """
        Phương pháp ĐỞN GIẢN NHẤT: Convert sang đen-trắng, loại bỏ tất cả màu
        """
        try:
            logger.info("Simple color removal: Chuyển thành đen-trắng thuần")
            
            # Convert sang grayscale trước
            gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
            
            # Thử nhiều phương pháp threshold
            
            # Method 1: Otsu (tự động)
            _, binary_otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            
            # Method 2: Adaptive (tốt cho lighting không đều)
            binary_adaptive = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                                  cv2.THRESH_BINARY, 11, 2)
            
            # Method 3: Custom threshold cao (để giữ text, loại bỏ màu nhạt)
            _, binary_high = cv2.threshold(gray, 140, 255, cv2.THRESH_BINARY)
            
            # Method 4: Custom threshold thấp (để giữ nhiều text hơn)
            _, binary_low = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY)
            
            # Chọn method dựa trên số lượng pixel đen (text)
            methods = [
                ("otsu", binary_otsu),
                ("adaptive", binary_adaptive), 
                ("high_thresh", binary_high),
                ("low_thresh", binary_low)
            ]
            
            # Tính tỷ lệ pixel đen cho mỗi method
            best_method = None
            best_score = 0
            
            for name, binary in methods:
                black_pixels = np.sum(binary == 0)  # Pixel đen
                total_pixels = binary.shape[0] * binary.shape[1]
                black_ratio = black_pixels / total_pixels
                
                # Text thường chiếm 5-20% ảnh
                if 0.03 < black_ratio < 0.25:  # Trong khoảng hợp lý
                    score = 1.0 - abs(black_ratio - 0.12)  # 12% là lý tưởng
                    if score > best_score:
                        best_score = score
                        best_method = (name, binary)
            
            # Nếu không có method nào phù hợp, dùng adaptive
            if best_method is None:
                best_method = ("adaptive", binary_adaptive)
            
            logger.info(f"Chọn method: {best_method[0]}")
            
            # Convert binary về RGB để tương thích
            result_rgb = cv2.cvtColor(best_method[1], cv2.COLOR_GRAY2RGB)
            
            return result_rgb
            
        except Exception as e:
            logger.warning(f"Lỗi simple color removal: {e}")
            return rgb_image
    
    def clean_text(self, text):
        """
        Làm sạch và chuẩn hóa text
        
        Args:
            text (str): Text thô từ OCR
            
        Returns:
            str: Text đã được làm sạch
        """
        if not text:
            return ""
        
        # Loại bỏ ký tự không mong muốn
        text = text.replace('\x0c', '')  # Form feed
        text = text.replace('\r', '')    # Carriage return
        
        # Chuẩn hóa dấu câu tiếng Việt
        replacements = {
            '...': '…',
            '--': '–',
            '``': '"',
            "''": '"',
        }
        
        for old, new in replacements.items():
            text = text.replace(old, new)
        
        # Loại bỏ khoảng trắng thừa
        lines = text.split('\n')
        cleaned_lines = []
        
        for line in lines:
            line = line.strip()
            if line:  # Chỉ giữ các dòng có nội dung
                cleaned_lines.append(line)
        
        return '\n'.join(cleaned_lines)
    
    def save_as_text(self, text, output_path):
        """
        Lưu text vào file .txt
        
        Args:
            text (str): Nội dung text
            output_path (str): Đường dẫn file output
        """
        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(text)
            logger.info(f"Đã lưu file text: {output_path}")
        except Exception as e:
            logger.error(f"Lỗi khi lưu file text: {e}")
    
    def save_as_docx(self, text, output_path):
        """
        Lưu text vào file Word (.docx)
        
        Args:
            text (str): Nội dung text
            output_path (str): Đường dẫn file output
        """
        try:
            doc = Document()
            
            # Cấu hình font cho tiếng Việt
            style = doc.styles['Normal']
            font = style.font
            font.name = 'Times New Roman'
            font.size = Inches(0.12)  # 12pt
            
            # Thêm nội dung
            paragraphs = text.split('\n\n')
            for paragraph_text in paragraphs:
                if paragraph_text.strip():
                    doc.add_paragraph(paragraph_text.strip())
            
            doc.save(output_path)
            logger.info(f"Đã lưu file Word: {output_path}")
            
        except Exception as e:
            logger.error(f"Lỗi khi lưu file Word: {e}")
    
    def convert_pdf(self, pdf_path, output_dir=None, save_text=True, save_docx=True):
        """
        Chuyển đổi PDF thành text và/hoặc DOC
        
        Args:
            pdf_path (str): Đường dẫn file PDF
            output_dir (str): Thư mục output (mặc định cùng thư mục với PDF)
            save_text (bool): Có lưu file .txt không
            save_docx (bool): Có lưu file .docx không
            
        Returns:
            dict: Kết quả chuyển đổi
        """
        pdf_path = Path(pdf_path)
        
        if not pdf_path.exists():
            logger.error(f"File PDF không tồn tại: {pdf_path}")
            return {"success": False, "error": "File không tồn tại"}
        
        # Tạo thư mục output
        if output_dir is None:
            output_dir = pdf_path.parent
        else:
            output_dir = Path(output_dir)
        
        output_dir.mkdir(exist_ok=True)
        
        # Tên file output
        base_name = pdf_path.stem
        
        try:
            # Chuyển PDF thành ảnh
            images = self.pdf_to_images(str(pdf_path))
            
            if not images:
                return {"success": False, "error": "Không thể chuyển đổi PDF thành ảnh"}
            
            # OCR từng trang
            all_text = []
            total_pages = len(images)
            
            for i, image in enumerate(images, 1):
                logger.info(f"Đang xử lý trang {i}/{total_pages}")
                page_text = self.image_to_text(image, is_direct_image=False)
                
                if page_text.strip():
                    all_text.append(f"--- TRANG {i} ---\n{page_text}")
            
            # Kết hợp text từ tất cả các trang
            final_text = "\n\n".join(all_text)
            
            if not final_text.strip():
                return {"success": False, "error": "Không nhận dạng được text nào"}
            
            # Lưu file
            result = {"success": True, "text": final_text, "files": []}
            
            if save_text:
                text_path = output_dir / f"{base_name}.txt"
                self.save_as_text(final_text, str(text_path))
                result["files"].append(str(text_path))
            
            if save_docx:
                docx_path = output_dir / f"{base_name}.docx"
                self.save_as_docx(final_text, str(docx_path))
                result["files"].append(str(docx_path))
            
            logger.info(f"Hoàn thành chuyển đổi PDF: {pdf_path}")
            return result
            
        except Exception as e:
            logger.error(f"Lỗi trong quá trình chuyển đổi: {e}")
            return {"success": False, "error": str(e)}
    
    def convert_image(self, image_path, output_dir=None, save_text=True, save_docx=True):
        """
        Chuyển đổi ảnh thành text và/hoặc DOC
        
        Args:
            image_path (str): Đường dẫn file ảnh
            output_dir (str): Thư mục output (mặc định cùng thư mục với ảnh)
            save_text (bool): Có lưu file .txt không
            save_docx (bool): Có lưu file .docx không
            
        Returns:
            dict: Kết quả chuyển đổi
        """
        image_path = Path(image_path)
        
        if not image_path.exists():
            logger.error(f"File ảnh không tồn tại: {image_path}")
            return {"success": False, "error": "File không tồn tại"}
        
        # Tạo thư mục output
        if output_dir is None:
            output_dir = image_path.parent
        else:
            output_dir = Path(output_dir)
        
        output_dir.mkdir(exist_ok=True)
        
        # Tên file output
        base_name = image_path.stem
        
        try:
            logger.info(f"Đang xử lý ảnh: {image_path}")
            
            # Mở ảnh
            image = Image.open(str(image_path))
            
            # OCR với xử lý đặc biệt cho ảnh trực tiếp
            text = self.image_to_text(image, is_direct_image=True)
            
            if not text.strip():
                return {"success": False, "error": "Không nhận dạng được text từ ảnh"}
            
            # Lưu file
            result = {"success": True, "text": text, "files": []}
            
            if save_text:
                text_path = output_dir / f"{base_name}.txt"
                self.save_as_text(text, str(text_path))
                result["files"].append(str(text_path))
            
            if save_docx:
                docx_path = output_dir / f"{base_name}.docx"
                self.save_as_docx(text, str(docx_path))
                result["files"].append(str(docx_path))
            
            logger.info(f"Hoàn thành chuyển đổi ảnh: {image_path}")
            return result
            
        except Exception as e:
            logger.error(f"Lỗi trong quá trình chuyển đổi ảnh: {e}")
            return {"success": False, "error": str(e)}

def main():
    """
    Hàm main để chạy từ command line
    """
    import argparse
    
    parser = argparse.ArgumentParser(description='Chuyển đổi PDF scan thành Text/DOC')
    parser.add_argument('pdf_file', help='Đường dẫn file PDF')
    parser.add_argument('-o', '--output', help='Thư mục output')
    parser.add_argument('--no-text', action='store_true', help='Không lưu file .txt')
    parser.add_argument('--no-docx', action='store_true', help='Không lưu file .docx')
    parser.add_argument('--tesseract', help='Đường dẫn Tesseract')
    
    args = parser.parse_args()
    
    # Khởi tạo converter
    converter = PDFToTextConverter(tesseract_path=args.tesseract)
    
    # Chuyển đổi
    result = converter.convert_pdf(
        args.pdf_file,
        output_dir=args.output,
        save_text=not args.no_text,
        save_docx=not args.no_docx
    )
    
    if result["success"]:
        print("✅ Chuyển đổi thành công!")
        print(f"📁 Các file đã tạo: {', '.join(result['files'])}")
    else:
        print(f"❌ Lỗi: {result['error']}")
        sys.exit(1)

if __name__ == "__main__":
    main()