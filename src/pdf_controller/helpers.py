import re
import string
import unicodedata
from math import ceil
from typing import Optional

import pymupdf
from unidecode import unidecode


def text_basic_cleaning(
    input_text: str,
    delete_accents: bool = True,
    delete_non_alphanumerical: bool = False,
    remove_extra_spaces: bool = False,
) -> str:
    """
    Apply a series of text cleaning operations to a string. The operations are:
    - Remove accents (if delete_accents is True).
    - Convert to uppercase.
    - Remove spaces at the beginning and end.
    - Remove non-alphanumeric characters (if delete_non_alphanumerical is True).

    Args:
            str: the input_text to clean.
            delete_accents (bool): whether to delete accents or not. Defaults to True.
            delete_non_alphanumerical (bool): whether to delete non-alphanumeric characters or not. Defaults to False.

    Returns:
            str: the cleaned text.
    """
    if input_text is None or input_text == "":
        return ""
    cleaned_text = str(input_text)
    if delete_accents:
        cleaned_text = unidecode(cleaned_text)
    cleaned_text = cleaned_text.upper()  # Convert to uppercase
    cleaned_text = cleaned_text.strip()  # Remove spaces at the beginning and end
    if delete_non_alphanumerical:
        cleaned_text = re.sub(r"[^A-Za-z0-9 ]", " ", cleaned_text)  # Substitute non-alphanumeric characters for spaces
    if remove_extra_spaces:
        cleaned_text = re.sub(r"\s+", " ", cleaned_text)
    return cleaned_text


def preprocess_text(
    input_text: str,
    rm_new_line_chars: bool = True,
    replace_bullet_points: bool = True,
    rm_consecutive_spaces: bool = True,
    rm_html_tags: bool = True,
    rm_urls: bool = True,
    rm_special_chars: bool = True,
):
    """
    Cleans and normalizes the input text by applying various preprocessing steps, including
    removing new line characters, replacing bullet points, collapsing multiple spaces,
    stripping HTML tags, eliminating URLs, and removing special characters.
    Params
    ------
            input_text (str): Text to be processed.
            rm_new_line_chars (bool): Whether to remove new line characters or not.
            replace_bullet_points (bool): Whether to replace bullet points with a standard character or not.
            rm_consecutive_spaces (bool): Whether to remove consecutive spaces or not.
            rm_html_tags (bool): Whether to remove HTML tags or not.
            rm_urls (bool): Whether to remove URLs or not.
            rm_special_chars (bool): Whether to remove special characters or not.

    Returns
    -------
            input_text (str): Processed text.
            Examples
    --------
    Remove new line characters:
            preprocess_text("Hello\\nWorld")
            'Hello World'

    Remove consecutive spaces:
            preprocess_text("This   is  a   test")
            'This is a test'

    Remove HTML tags:
            preprocess_text("<p>Sample text</p>")
            'Sample text'

    Remove URLs:
            preprocess_text("Visit https://example.com for info")
            'Visit  for info'

    Remove special characters:
            preprocess_text("Café & Restaurant")
            'Cafe  Restaurant'

    Replace bullet points:
            preprocess_text("• Item 1\\n• Item 2", replace_bullet_points=True)
            '- Item 1 Item 2'
    """
    add_hyphen = False

    if rm_new_line_chars:
        input_text = input_text.replace("\r\n", " ").replace("\r", " ").replace("\n", " ").replace("\t", " ").strip()
    if rm_consecutive_spaces:
        input_text = re.sub(r"\s{2,}", " ", input_text.strip())
    if rm_html_tags:
        input_text = re.sub(r"<.*?>", "", input_text)
    if rm_urls:
        input_text = re.sub(r"http\S+", "", input_text)
        input_text = re.sub(r"www\S+", "", input_text)
    if rm_special_chars:
        if replace_bullet_points and re.fullmatch(r"\?\s+.+\s*", input_text.encode("ASCII", "replace").decode("utf-8")):
            add_hyphen = True
        # Convert special characters to standard ASCII characters
        input_text = unicodedata.normalize("NFKD", input_text).encode("ASCII", "ignore").decode("utf-8")
        # Remove special characters, those that are not letters, numbers or spaces (e.g., !,?,@,#,$,%,&,*,(,),-,_,=,+, etc.)
        # input_text = re.sub(r'[^\w\s\.]', ' ', input_text)
    return ("- " if add_hyphen else "") + input_text.strip()


def find_tables_in_page(
    pdf_object: pymupdf.Document, page_id: int, strategy: str = "lines_strict"
) -> list[pymupdf.table.Table]:
    """
    Find tables in a specific page in the PDF file.

    Params
    ------
            pdf_object: The PDF object in pymupdf.
            page_id (int): The page number (starting from 0) to search for tables.
            strategy (str): The strategy to use to find tables. Default is 'lines_strict'.

    Returns
    -------
            (List[pymupdf.table.Table]): The list of tables found in the page.
    """

    tables_in_page = pdf_object[page_id].find_tables(strategy=strategy).tables

    return tables_in_page


def split_into_lines(text: str) -> list[str]:
    """
    Splits the input text into lines or paragraphs. Each line is stripped of leading and trailing whitespaces.

    Params
    ------
            text (str): Input text to be split.

    Returns
    -------
            (List[str]): List of lines or paragraphs.
    """
    lines = [preprocess_text(line, rm_new_line_chars=False) for line in text.splitlines()]
    return [line for line in lines if line != ""]


def split_into_sentences(text: str) -> list[str]:
    """
    Splits text into sentences separated by 2 characters followed by a dot and a space. Using 2 characters avoids
    splitting bullet points that start with letters.

    Params
    ------
            text (str): Input text to be split.

    Returns
    -------
            (List[str]): List of sentences.
    """
    sentences = re.split(r"[a-zA-Z]{2}\. ", text)
    separators = re.findall(r"[a-zA-Z]{2}\. ", text)
    return [sentence + separators[i][:2] for i, sentence in enumerate(sentences[:-1])] + [sentences[-1]]


def line_is_section_title(text: str, lines: list[str], line_id: int, section_titles=None) -> tuple[Optional[str], int]:
    """
    Checks if a line is all or part of a section title
    """
    if section_titles is None:
        section_titles = []
    if remove_punctuation(text) in [remove_punctuation(section.section_name) for section in section_titles]:
        return text, line_id + 1
    elif any(
        remove_punctuation(section.section_name).startswith(remove_punctuation(text)) for section in section_titles
    ):
        text += f" {lines[line_id + 1]}"
        return line_is_section_title(text, lines, line_id + 1, section_titles)
    else:
        return None, -1


def is_paragraph_completed(lines: list[str], line_id: int, section_titles=None):
    """
    Check if the paragraph is completed based on the current line and the next line.
    """
    if section_titles is None:
        section_titles = []
    return (
        # Last line
        line_id == len(lines) - 1
        # Next line is empty
        or lines[line_id + 1] == ""
        # Next line is part of a section title
        or len(section_titles) > 0
        and line_is_section_title(lines[line_id + 1], lines, line_id + 1, section_titles)[0]
        # Next line starts with an uppercase letter and current line ends with a period or colon
        or lines[line_id + 1][0].isupper()
        and lines[line_id][-1] in [".", ":"]
        # Next line starts with a non-alphanumeric character
        or not lines[line_id + 1][0].isalnum()
        # Next line is part of an ordered list
        or re.match(r"^\d+[\.\)-]", lines[line_id + 1])
        or re.match(r"^[a-z][\.\)-]", lines[line_id + 1])
        # Last item of list
        or (
            lines[line_id].startswith("- ")
            or re.match(r"^\d+[\.\)-]", lines[line_id])
            or re.match(r"^[a-z][\.\)-]", lines[line_id])
        )
        and lines[line_id + 1][0].isupper()
    )


def remove_punctuation(text: str) -> str:
    """
    Remove punctuation from the text, convert it to lowercase and remove leading and trailing whitespaces.
    """
    return text.translate(str.maketrans("", "", string.punctuation)).lower().strip()


def resize(width, height):
    if width > 1024 or height > 1024:
        if width > height:
            height = int(height * 1024 / width)
            width = 1024
        else:
            width = int(width * 1024 / height)
            height = 1024
    return width, height
