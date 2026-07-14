import os
import sys
from pathlib import Path
import fitz  # PyMuPDF

# Add workspace directory to python path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from app.services.detector import detector_service  # noqa: E402


def draw_boxes_on_pdf(pdf_path, output_path=None):
    if not os.path.exists(pdf_path):
        print(f"Error: PDF file not found at '{pdf_path}'")
        return

    if not output_path:
        output_path = pdf_path.replace(".pdf", "_annotated.pdf")

    print(f"Opening PDF: {pdf_path}")
    doc = fitz.open(pdf_path)

    signatures_found = 0

    for page_num in range(len(doc)):
        page = doc[page_num]

        # 1. Render PDF page to image (pixmap) at 150 DPI for signature detection
        pix = page.get_pixmap(dpi=150)
        image_bytes = pix.tobytes("png")

        # 2. Run detection locally using our detector service
        try:
            results = detector_service.detect(
                image_bytes=image_bytes,
                conf_threshold=0.35,
                iou_threshold=0.45,
            )
        except Exception as e:
            print(f"Error running signature detection on page {page_num + 1}: {e}")
            continue

        if results["has_signature"]:
            print(f"Page {page_num + 1}: Found {len(results['boxes'])} signatures.")

            # 3. Calculate scaling factors between rendered image and original PDF page
            scale_x = page.rect.width / pix.width
            scale_y = page.rect.height / pix.height

            for box in results["boxes"]:
                x1, y1, x2, y2 = box

                # Scale coordinates back to original PDF vector coordinates
                pdf_box = fitz.Rect(
                    x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y
                )

                # Draw red rectangle on the PDF vector page
                page.draw_rect(pdf_box, color=(1, 0, 0), width=2)
                signatures_found += 1

    # Save the annotated PDF
    doc.save(output_path)
    print(f"\nDone! Detected {signatures_found} signatures.")
    print(f"Saved annotated PDF to: {output_path}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python scripts/draw_signature_boxes.py <path_to_pdf>")
    else:
        draw_boxes_on_pdf(sys.argv[1])
