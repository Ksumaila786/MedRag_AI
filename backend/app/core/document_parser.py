import os
import io
import logging
from typing import List, Tuple, Optional
import numpy as np
from PIL import Image
import pymupdf  # PyMuPDF
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import settings

logger = logging.getLogger(__name__)

# Medical report specific separators for semantic chunking
MEDICAL_SEPARATORS = [
    "\nAssessments",
    "\nVital Signs",
    "\nPast Medical History",
    "\nReview of Systems",
    "\nCurrent Medications",
    "\nDIAGNOSIS",
    "\nFINDINGS",
    "\nIMPRESSION",
    "\nLABORATORY REPORT",
    "\n\n",
    "\n",
    " ",
    ""
]


class DocumentParser:
    """Handles text extraction from PDFs and medical report images with multi-engine OCR support."""

    def __init__(self):
        self._paddle_ocr = None
        self._easy_ocr = None
        self._ocr_initialized = False

    def _init_ocr(self):
        """Initializes OCR engines with graceful fallbacks."""
        if self._ocr_initialized:
            return

        # 1. Attempt PaddleOCR
        try:
            from paddleocr import PaddleOCR
            self._paddle_ocr = PaddleOCR(
                use_angle_cls=True,
                lang=settings.OCR_LANG,
                use_gpu=settings.OCR_USE_GPU,
                show_log=False
            )
            logger.info(f"PaddleOCR initialized successfully (use_gpu={settings.OCR_USE_GPU}).")
        except Exception as e:
            logger.warning(f"PaddleOCR not available or failed to load: {e}")
            self._paddle_ocr = None

        # 2. Attempt EasyOCR as fallback
        if self._paddle_ocr is None:
            try:
                import easyocr
                self._easy_ocr = easyocr.Reader(['en'], gpu=settings.OCR_USE_GPU)
                logger.info("EasyOCR initialized successfully as fallback OCR engine.")
            except Exception as e:
                logger.warning(f"EasyOCR not available: {e}")
                self._easy_ocr = None

        self._ocr_initialized = True

    def _ocr_numpy_image(self, img_np: np.ndarray) -> List[str]:
        """Runs OCR on a numpy image using available engines (PaddleOCR -> EasyOCR -> PyTesseract)."""
        self._init_ocr()
        extracted_lines: List[str] = []

        # Try PaddleOCR
        if self._paddle_ocr is not None:
            try:
                res = self._paddle_ocr.ocr(img_np, cls=True)
                if res and res[0]:
                    for line in res[0]:
                        text = line[1][0]
                        if text and text.strip():
                            extracted_lines.append(text.strip())
                    return extracted_lines
            except Exception as e:
                logger.warning(f"PaddleOCR inference failed: {e}. Trying secondary OCR engine.")

        # Try EasyOCR
        if self._easy_ocr is not None:
            try:
                res = self._easy_ocr.readtext(img_np)
                for bbox, text, score in res:
                    if text and text.strip():
                        extracted_lines.append(text.strip())
                return extracted_lines
            except Exception as e:
                logger.warning(f"EasyOCR inference failed: {e}")

        # Try PyTesseract as last resort
        try:
            import pytesseract
            text = pytesseract.image_to_string(Image.fromarray(img_np))
            if text and text.strip():
                return [line.strip() for line in text.splitlines() if line.strip()]
        except Exception:
            pass

        return extracted_lines

    def extract_text_from_pdf(self, file_bytes: bytes, filename: str = "") -> str:
        """Extracts text from PDF. Uses native text extraction first; 
        falls back to OCR for scanned pages where text is sparse or absent."""
        extracted_lines: List[str] = []
        
        try:
            doc = pymupdf.open(stream=file_bytes, filetype="pdf")
            
            for page_num, page in enumerate(doc):
                native_text = page.get_text("text").strip()
                
                # If page has sufficient native text (digital PDF), extract directly
                if native_text and len(native_text) > 40:
                    extracted_lines.append(native_text)
                    continue
                
                # Scanned or sparse page: render and run OCR
                try:
                    pix = page.get_pixmap(dpi=300)
                    img_bytes = pix.tobytes("png")
                    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                    img_np = np.array(img)
                    
                    ocr_lines = self._ocr_numpy_image(img_np)
                    if ocr_lines:
                        extracted_lines.extend(ocr_lines)
                    elif native_text:
                        extracted_lines.append(native_text)
                except Exception as ocr_err:
                    logger.warning(f"OCR failed for page {page_num} in {filename}: {ocr_err}")
                    if native_text:
                        extracted_lines.append(native_text)

            doc.close()
        except Exception as e:
            logger.error(f"Failed to process PDF {filename}: {e}")
            raise RuntimeError(f"PDF extraction error: {str(e)}")

        return "\n".join(extracted_lines)

    def extract_text_from_image(self, file_bytes: bytes, filename: str = "") -> str:
        """Extracts text from image file (PNG, JPG, JPEG) using OCR engines."""
        self._init_ocr()

        if self._paddle_ocr is None and self._easy_ocr is None:
            # Check if PyTesseract is available
            try:
                import pytesseract
                img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
                text = pytesseract.image_to_string(img)
                if text and text.strip():
                    return text
            except Exception:
                pass

            raise RuntimeError(
                "No OCR engine is installed to extract text from image files. "
                "Please run 'pip install paddlepaddle paddleocr' or 'pip install easyocr' in your backend environment."
            )

        try:
            img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
            img_np = np.array(img)
            
            lines = self._ocr_numpy_image(img_np)
            if not lines:
                raise RuntimeError(f"No text could be detected in image {filename}.")
                
            return "\n".join(lines)
        except Exception as e:
            logger.error(f"Failed to OCR image {filename}: {e}")
            raise RuntimeError(f"Image extraction error: {str(e)}")

    def extract_text(self, file_bytes: bytes, filename: str) -> str:
        """Determines file type and extracts all text content."""
        ext = os.path.splitext(filename)[1].lower()
        if ext == ".pdf":
            return self.extract_text_from_pdf(file_bytes, filename)
        elif ext in [".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp"]:
            return self.extract_text_from_image(file_bytes, filename)
        else:
            # Fallback to UTF-8 text decode for txt or markdown files
            try:
                return file_bytes.decode("utf-8")
            except Exception:
                raise ValueError(f"Unsupported file format: {ext}")

    def chunk_text(self, text: str, chunk_size: int = 350, chunk_overlap: int = 120) -> List[str]:
        """Splits extracted text into semantic medical chunks."""
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=MEDICAL_SEPARATORS
        )
        chunks = splitter.split_text(text)
        return [c.strip() for c in chunks if c.strip()]


# Global default parser instance
parser = DocumentParser()
