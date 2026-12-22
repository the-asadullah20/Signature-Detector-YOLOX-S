import base64
import io
import os
import time
import fitz  # PyMuPDF
import numpy as np
from PIL import Image, ImageDraw
import onnxruntime as ort
from app.config import settings
from app.services.model_download import ensure_model_downloaded


class SignatureDetector:
    def __init__(self):
        # No I/O here -- constructing the module-level singleton below must
        # never touch the network or filesystem. Loading happens lazily on
        # first use (warmup() at FastAPI startup, or detect() otherwise), so
        # merely importing this module (e.g. test collection) can't trigger
        # an HF download.
        self.session = None
        self.input_size = None  # (height, width), set once a model is loaded

    def _load_model(self):
        if not os.path.exists(settings.MODEL_PATH):
            ensure_model_downloaded(settings.MODEL_PATH, settings.MODEL_FILENAME)

        if not os.path.exists(settings.MODEL_PATH):
            print(f"Warning: Model file not found at {settings.MODEL_PATH}.")
            return

        # Optimize Session Options for fast CPU execution
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            settings.MODEL_PATH, sess_options=opts, providers=["CPUExecutionProvider"]
        )

        # The exported graph has a static H/W (only batch is a dynamic axis), so
        # read the input size straight off the model instead of hardcoding it --
        # this is what keeps preprocessing in sync with whatever size the
        # checkpoint was actually exported at (see scripts/export_onnx.py).
        input_shape = self.session.get_inputs()[0].shape  # [batch, 3, H, W]
        self.input_size = (int(input_shape[2]), int(input_shape[3]))

        print(
            f"ONNX Inference Session loaded successfully on CPU from: "
            f"{settings.MODEL_PATH} (input size {self.input_size[0]}x{self.input_size[1]})"
        )

    def warmup(self):
        """
        Warm up the model with dummy input to trigger compilation of the ONNX execution graph.
        """
        if self.session is None:
            self._load_model()
        if self.session is not None:
            input_name = self.session.get_inputs()[0].name
            output_name = self.session.get_outputs()[0].name
            h, w = self.input_size
            dummy_input = np.zeros((1, 3, h, w), dtype=np.float32)
            self.session.run([output_name], {input_name: dummy_input})
            print("ONNX Model warmup execution completed successfully.")

    def preprocess(self, image_bytes: bytes):
        """
        Preprocess raw image bytes:
        1. Load image and convert to RGB.
        2. Letterbox resize to the model's input size.
        3. Convert to float32 NumPy array.
        4. Swap channels from RGB to BGR (YOLOX expectation).
        5. Transpose shape from HWC to CHW.
        6. Expand dimensions to (1, 3, H, W).
        """
        img = Image.open(io.BytesIO(image_bytes))
        if img.mode != "RGB":
            img = img.convert("RGB")

        orig_w, orig_h = img.size
        th, tw = self.input_size

        # Scale factor
        scale = min(tw / orig_w, th / orig_h)
        nw, nh = int(orig_w * scale), int(orig_h * scale)

        # Resize keeping aspect ratio
        img_resized = img.resize((nw, nh), Image.Resampling.BILINEAR)

        # Pad to target input size with YOLOX background color (114)
        padded_img = Image.new("RGB", (tw, th), (114, 114, 114))
        padded_img.paste(img_resized, (0, 0))

        # Convert to numpy array
        img_data = np.array(padded_img, dtype=np.float32)

        # Convert RGB to BGR
        img_data = img_data[:, :, [2, 1, 0]]

        # HWC to CHW
        img_data = img_data.transpose(2, 0, 1)

        # Add batch dimension (1, 3, 416, 416)
        img_data = np.expand_dims(img_data, axis=0)

        return img_data, scale, orig_w, orig_h

    def nms(self, boxes: np.ndarray, scores: np.ndarray, iou_threshold: float):
        """
        Non-Maximum Suppression (NMS) in pure NumPy.
        """
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]

        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]

        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)

            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])

            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            inter = w * h

            ovr = inter / (areas[i] + areas[order[1:]] - inter + 1e-16)

            inds = np.where(ovr <= iou_threshold)[0]
            order = order[inds + 1]

        return keep

    def detect(self, image_bytes: bytes, conf_threshold: float, iou_threshold: float):
        if self.session is None:
            # Lazy load model if it was not available at init
            self._load_model()
            if self.session is None:
                raise RuntimeError(
                    "Model file not found. Please run model export first."
                )

        start_time = time.time()

        # 1. Preprocess
        img_data, scale, orig_w, orig_h = self.preprocess(image_bytes)

        # 2. Run ONNX Session
        input_name = self.session.get_inputs()[0].name
        output_name = self.session.get_outputs()[0].name

        outputs = self.session.run([output_name], {input_name: img_data})[0]
        predictions = outputs[
            0
        ]  # Shape: (3549, 6) -> [x_center, y_center, w, h, obj_score, class_score]

        # 3. Postprocess
        boxes = predictions[:, :4]
        obj_scores = predictions[:, 4]
        class_scores = predictions[:, 5]
        scores = obj_scores * class_scores

        # Filter detections above confidence threshold
        keep_indices = scores > conf_threshold
        filtered_boxes = boxes[keep_indices]
        filtered_scores = scores[keep_indices]

        result_boxes = []
        box_scores = []
        max_score = 0.0

        if len(filtered_boxes) > 0:
            # Convert center-format [x_center, y_center, w, h] to corner-format [x1, y1, x2, y2]
            x_center = filtered_boxes[:, 0]
            y_center = filtered_boxes[:, 1]
            w = filtered_boxes[:, 2]
            h = filtered_boxes[:, 3]

            x1 = x_center - w / 2
            y1 = y_center - h / 2
            x2 = x_center + w / 2
            y2 = y_center + h / 2

            # Scale coordinates back to original image size
            x1 = np.clip(x1 / scale, 0, orig_w)
            y1 = np.clip(y1 / scale, 0, orig_h)
            x2 = np.clip(x2 / scale, 0, orig_w)
            y2 = np.clip(y2 / scale, 0, orig_h)

            boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)

            # Apply NMS
            keep = self.nms(boxes_xyxy, filtered_scores, iou_threshold)

            final_boxes = boxes_xyxy[keep]
            final_scores = filtered_scores[keep]

            for box, score in zip(final_boxes, final_scores):
                result_boxes.append([int(round(coord)) for coord in box])
                box_scores.append(round(float(score), 4))

            if len(final_scores) > 0:
                max_score = float(np.max(final_scores))

        annotated_b64 = None
        if len(result_boxes) > 0:
            annotated_bytes = self.draw_boxes_on_image(
                image_bytes, result_boxes, box_scores
            )
            annotated_b64 = base64.b64encode(annotated_bytes).decode("ascii")

        inference_time_ms = (time.time() - start_time) * 1000

        response = {
            "has_signature": len(result_boxes) > 0,
            "count": len(result_boxes),
            "confidence": round(max_score, 4),
            "confidences": box_scores,
            "boxes": result_boxes,
            "inference_time_ms": round(inference_time_ms, 2),
        }
        if annotated_b64 is not None:
            response["annotated_image_base64"] = annotated_b64
        return response

    def draw_boxes_on_image(
        self,
        image_bytes: bytes,
        boxes: list,
        scores: list | None = None,
    ) -> bytes:
        """Draw all detected signature bounding boxes onto the image and return PNG bytes."""
        img = Image.open(io.BytesIO(image_bytes))
        if img.mode != "RGB":
            img = img.convert("RGB")

        if boxes:
            draw = ImageDraw.Draw(img)
            line_width = max(2, int(min(img.size) * 0.004))

            for idx, box in enumerate(boxes):
                x1, y1, x2, y2 = box
                draw.rectangle([x1, y1, x2, y2], outline=(220, 38, 38), width=line_width)

                label = (
                    f"signature {scores[idx]:.2f}"
                    if scores is not None and idx < len(scores)
                    else "signature"
                )
                text_bbox = draw.textbbox((0, 0), label)
                text_w = text_bbox[2] - text_bbox[0]
                text_h = text_bbox[3] - text_bbox[1]
                pad = 3
                label_y1 = max(0, y1 - text_h - pad * 2)
                label_y2 = label_y1 + text_h + pad * 2
                draw.rectangle(
                    [x1, label_y1, x1 + text_w + pad * 2, label_y2],
                    fill=(220, 38, 38),
                )
                draw.text((x1 + pad, label_y1 + pad), label, fill=(255, 255, 255))

        out = io.BytesIO()
        img.save(out, format="PNG")
        return out.getvalue()

    def detect_pdf(
        self,
        pdf_bytes: bytes,
        conf_threshold: float,
        iou_threshold: float,
        dpi: int = 150,
    ):
        """
        Render each page of a PDF and run signature detection on every page.
        Returns page-level signature presence and bounding boxes (in both
        rendered-image pixel coordinates and original PDF point coordinates).
        """
        start_time = time.time()

        try:
            doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        except Exception as e:
            raise ValueError(f"Invalid PDF file: {str(e)}") from e

        with doc:
            if len(doc) == 0:
                raise ValueError("PDF file has no pages.")

            pages = []
            pages_with_signatures = []
            total_signatures = 0

            for page_idx in range(len(doc)):
                page = doc[page_idx]
                pix = page.get_pixmap(dpi=dpi)
                image_bytes = pix.tobytes("png")

                page_result = self.detect(
                    image_bytes=image_bytes,
                    conf_threshold=conf_threshold,
                    iou_threshold=iou_threshold,
                )

                scale_x = page.rect.width / pix.width if pix.width > 0 else 1.0
                scale_y = page.rect.height / pix.height if pix.height > 0 else 1.0
                pdf_boxes = [
                    [
                        round(x1 * scale_x, 2),
                        round(y1 * scale_y, 2),
                        round(x2 * scale_x, 2),
                        round(y2 * scale_y, 2),
                    ]
                    for x1, y1, x2, y2 in page_result["boxes"]
                ]

                page_number = page_idx + 1
                if page_result["has_signature"]:
                    pages_with_signatures.append(page_number)
                    total_signatures += len(page_result["boxes"])

                page_entry = {
                    "page": page_number,
                    "has_signature": page_result["has_signature"],
                    "count": page_result.get("count", len(page_result["boxes"])),
                    "confidence": page_result["confidence"],
                    "confidences": page_result.get("confidences", []),
                    "boxes": page_result["boxes"],
                    "pdf_boxes": pdf_boxes,
                    "page_size": {
                        "width": round(float(page.rect.width), 2),
                        "height": round(float(page.rect.height), 2),
                    },
                    "image_size": {
                        "width": pix.width,
                        "height": pix.height,
                    },
                    "inference_time_ms": page_result["inference_time_ms"],
                }
                if page_result["has_signature"] and page_result.get(
                    "annotated_image_base64"
                ):
                    page_entry["annotated_image_base64"] = page_result[
                        "annotated_image_base64"
                    ]
                pages.append(page_entry)

        total_time_ms = (time.time() - start_time) * 1000

        return {
            "total_pages": len(pages),
            "has_signature": len(pages_with_signatures) > 0,
            "pages_with_signatures": pages_with_signatures,
            "total_signatures": total_signatures,
            "inference_time_ms": round(total_time_ms, 2),
            "pages": pages,
        }

    def annotate_pdf(
        self,
        pdf_bytes: bytes,
        conf_threshold: float,
        iou_threshold: float,
        dpi: int = 150,
    ) -> tuple[bytes | None, dict]:
        """
        Draw red bounding boxes on every detected signature and return a PDF
        containing only the pages that have signatures (or None if none found).
        """
        results = self.detect_pdf(
            pdf_bytes=pdf_bytes,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
            dpi=dpi,
        )
        if not results["has_signature"]:
            return None, results

        src_doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        out_doc = fitz.open()
        with src_doc, out_doc:
            for page_info in results["pages"]:
                if not page_info["has_signature"]:
                    continue
                src_idx = page_info["page"] - 1
                out_doc.insert_pdf(src_doc, from_page=src_idx, to_page=src_idx)
                out_page = out_doc[-1]
                for x1, y1, x2, y2 in page_info["pdf_boxes"]:
                    out_page.draw_rect(
                        fitz.Rect(x1, y1, x2, y2), color=(1, 0, 0), width=2
                    )
            return out_doc.tobytes(), results


# Global singleton instance
detector_service = SignatureDetector()
