from docling.document_converter import DocumentConverter

converter = DocumentConverter()

def pdf_to_markdown(pdf_path, page_range=None):
    if page_range is None:
        result = converter.convert(pdf_path)
    else:
        result = converter.convert(pdf_path, page_range=page_range)
    md_text = result.document.export_to_markdown()
    return md_text