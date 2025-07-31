import re
from typing import Optional

import numpy as np
import pymupdf
from .helpers import find_tables_in_page, is_paragraph_completed, preprocess_text, split_into_lines


class PDFController:
    def __init__(
        self,
        document: pymupdf.Document,
    ):
        if not isinstance(document, pymupdf.Document):
            raise TypeError(
                f"The document must be an instance of pymupdf.Document. The document is in {type(document)} format."
            )
        self.document = document
        self.processed_text = None

    def extract_processed_text_per_page(
        self,
        separator: str = "\n",
        first_page: int = 0,
        last_page: Optional[int] = None,
    ) -> dict:
        """Extract raw text and convert it to a processed format per page of the PDF"""
        text_per_page = {}
        for page_id in range(
            first_page, len(self.document) if not last_page or last_page > len(self.document) else last_page
        ):
            raw_text = self.extract_raw_text(separator, first_page=page_id, last_page=page_id + 1)
            processed_text = self.format_text(raw_text)
            text_per_page[page_id] = processed_text
        return text_per_page

    def extract_processed_text(
        self,
        separator: str = "\n",
        first_page: int = 0,
        last_page: Optional[int] = None,
    ) -> str:
        """Extract raw text and convert it to a processed format."""

        raw_text = self.extract_raw_text(separator, first_page, last_page)
        processed_text = self.format_text(raw_text)
        self.processed_text = processed_text
        return processed_text

    def extract_raw_text(
        self,
        separator: str = "\n",
        first_page: int = 0,
        last_page: Optional[int] = None,
    ) -> str:
        """
        Extract the raw text from the PDF document. This function concatenates the text of all pages into a single string.

        Params
        ------
                separator (str): The separator to use between pages. Default is "\r\n".
                first_page (int): The page id (starting from 0) from which to start extracting text. Default is 0.
                last_page (int): The page id (starting from 0) until which to extract text. Default is None. If None, this
                        function will extract text from `first_page` to the last page of the document.
                ignore_header_footer (bool): Whether to ignore header and footer lines or not. Default is True.

        Returns
        -------
                pdf_text (str): The raw text of the document between the specified pages.
        """

        # Extract the text of the pages starting from the first page after the table of contents
        pdf_text = ""
        for page_id in range(
            first_page, len(self.document) if not last_page or last_page > len(self.document) else last_page
        ):
            # It seems that the package "pypdfium2" separates lines by "\r\n" by default
            page = self.document.load_page(page_id)
            page_text = page.get_text("text")

            # Split the text into lines removing the ones contained in the header and footer
            page_lines = split_into_lines(text=page_text)
            tables_in_page = find_tables_in_page(self.document, page_id)

            # Identify the blocks of lines corresponding to each table in the page
            lines_ids_w_table_content = []
            for line_id, line in enumerate(page_lines):
                for table_id, table in enumerate(tables_in_page):
                    if all(
                        word in preprocess_text(table.to_markdown(clean=False))
                        for word in preprocess_text(line).split()
                    ):
                        page_lines[line_id] = f"[PAGE_{page_id}_TABLE_{table_id}]"
                        lines_ids_w_table_content.append(line_id)
                        break

            # Naive correction of the lines that refer to other tables or no table at all
            seen_full_tables = []
            for line_id in lines_ids_w_table_content:
                current_line = page_lines[line_id]
                prev_line = page_lines[line_id - 1] if line_id > 0 else None

                if (
                    prev_line is not None
                    and re.fullmatch(pattern=r"\[PAGE_\d+_TABLE_\d+\]", string=prev_line)
                    and prev_line != current_line
                ):
                    # If the previous line is a table reference and the current line is not the same table, then we assume that we have seen the previous table completely
                    if current_line not in seen_full_tables:
                        seen_full_tables.append(prev_line)
                    # If not, we assume that the current line is part of the previous table that we are still seeing
                    else:
                        page_lines[line_id] = prev_line

            # Remove duplicate lines that refer to the same table
            lines_ids_to_remove = []
            for i, line_id in enumerate(lines_ids_w_table_content):
                if i == 0:
                    seen_full_tables = [page_lines[line_id]]
                elif page_lines[line_id] not in seen_full_tables:
                    seen_full_tables.append(page_lines[line_id])
                else:
                    lines_ids_to_remove.append(line_id)
            page_lines = list(np.delete(page_lines, lines_ids_to_remove))

            # Put the lines back together
            page_text = separator.join(page_lines)

            pdf_text += (page_text + separator) if page_id + 1 < len(self.document) else page_text

        return pdf_text

    def get_table_in_markdown_format(self, page_id: int, table_id: int) -> str:
        """
        Get the table in Markdown format from a specific page in the PDF file.

        Params
        ------
                page_id (int): The page number (starting from 0) to search for the table.
                table_id (int): The table number (starting from 0) to get.

        Returns
        -------
                (str): The table in Markdown format.
        """
        tables_in_page = find_tables_in_page(self.document, page_id)
        return tables_in_page[table_id].to_markdown(clean=False)

    def format_text(self, text: str) -> str:
        """
        Format the text of the document by adding section titles and tables in Markdown format and joining sentences
        that belong to the same paragraph.

        Params
        ------
                text (str): The text of the document.

        Returns
        -------
                (str): The formatted text of the document.
        """

        formatted_text = []
        paragraph = []
        skip_to_line_id = -1
        # lines = split_into_lines(text)
        lines = text.split("\n")

        for line_id, line in enumerate(lines):
            if line_id < skip_to_line_id:
                continue
            # If the line is a table reference, add the table in Markdown format
            if re.fullmatch(pattern=r"\[PAGE_\d+_TABLE_\d+\]", string=line):
                matches = re.findall(r"\[PAGE_(\d+)_TABLE_(\d+)\]", line)
                page_id, table_id = matches[0]
                markdown_table = self.get_table_in_markdown_format(page_id=int(page_id), table_id=int(table_id))
                formatted_text.append(markdown_table.strip("\n"))
                continue
            # Otherwise, add the line as a new sentence to the paragraph
            else:
                paragraph.append(line)

            if is_paragraph_completed(lines, line_id):
                formatted_text.append("\n".join(paragraph))
                paragraph = []

        return "\n\n".join(formatted_text)
