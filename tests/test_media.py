import unittest
from io import BytesIO
from PIL import Image, ImageDraw, ImageFont
from scamshield.media import extract_image, extract_pdf, analyze_extraction, Extraction

def sample_image():
    im=Image.new("RGB",(1200,340),"white")
    draw=ImageDraw.Draw(im)
    font=ImageFont.load_default(size=42)
    draw.text((40,65),"Congratulations! You won a cash prize.",fill="black",font=font)
    draw.text((40,145),"Pay a registration fee now.",fill="black",font=font)
    return im

def pdf_with_text(text):
    # Simple synthetic one-page text PDF; no additional authoring dependency.
    stream=f"BT /F1 14 Tf 40 700 Td ({text}) Tj ET".encode("ascii")
    objects=[b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length "+str(len(stream)).encode()+b" >>\nstream\n"+stream+b"\nendstream"]
    out=bytearray(b"%PDF-1.4\n"); offsets=[0]
    for i,obj in enumerate(objects,1):
        offsets.append(len(out));out.extend(f"{i} 0 obj\n".encode()+obj+b"\nendobj\n")
    xref=len(out);out.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode())
    for off in offsets[1:]: out.extend(f"{off:010d} 00000 n \n".encode())
    out.extend(f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    return bytes(out)

class MediaTests(unittest.TestCase):
    def test_image_ocr(self):
        b=BytesIO(); sample_image().save(b,format="PNG")
        result=extract_image(b.getvalue())
        self.assertIn("registration",result.text.lower())
        self.assertIn("Payment or advance fee",analyze_extraction(result)["signals"])
        self.assertEqual(analyze_extraction(result)["level"],"Review manually")
    def test_embedded_pdf(self):
        result=extract_pdf(pdf_with_text("Please pay a registration fee to claim your reward now."))
        self.assertIn("registration fee", result.text)
        self.assertEqual(result.sources,["Page 1: embedded text"])
    def test_scanned_pdf(self):
        b=BytesIO();sample_image().save(b,format="PDF",resolution=150)
        result=extract_pdf(b.getvalue())
        self.assertIn("registration",result.text.lower())
        self.assertIn("Page 1: visual OCR",result.sources)
    def test_invalid_empty(self):
        for function in [extract_image,extract_pdf]:
            with self.assertRaises(ValueError): function(b"")
            with self.assertRaises(ValueError): function(b"not a valid file")
    def test_unreadable_is_uncertain(self):
        r=analyze_extraction(Extraction("",[],1,1,False,None))
        self.assertIsNone(r["score"])
        self.assertEqual(r["level"],"Review manually")

if __name__ == "__main__": unittest.main()
