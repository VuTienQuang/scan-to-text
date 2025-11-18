from pdf_to_text import PDFToTextConverter

converter = PDFToTextConverter()

# Chuyển PDF
result = converter.convert_pdf("test.pdf")
print(result["text"])