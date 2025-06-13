import os

import time
from datetime import datetime, timedelta

import requests

from .pymed.api import PubMed


class PubMedAPIQuery:
    _default_api_key = os.environ.get("PUBMED_API_KEY", None)
    _default_email = os.environ.get("PUBMED_EMAIL", None)

    def __init__(self, api_key=None, email=None, data_folder=None):
        self.api_key = api_key if api_key is not None else self._default_api_key
        self.email = email if email is not None else self._default_email
        self.data_folder = data_folder
        self.pubmed = PubMed(tool="MyTool", email=self.email)
        self.pubmed.parameters.update({"api_key": self.api_key})

    _query = "(randomized controlled trial[pt] OR controlled clinical trial[pt] OR ((randomized[tiab] OR randomised[tiab]) AND controlled[tiab] AND trial[tiab]) OR therapy/broad[filter] OR diagnosis/broad[filter] OR etiology/broad[filter] OR prognosis/broad[filter] OR clinical prediction guides/broad[filter] ) AND Humans[mh] NOT (Animals[mh] NOT Humans[mh]) NOT (Review[pt] OR Systematic Review[pt])"

    @staticmethod
    def get_last_scraped_date():
        raise NotImplementedError(
            "This method should be implemented in a subclass to return the last scraped date in YYYY/MM/DD format."
        )
        # Check in the folder ../../registry if there is a file called pubmed_last_scraped_date.txt with a date in the
        # format YYYY/MM/DD and return it, and if it doesn't exist, return the date 1900/01/01
        # with open(os.path.join("registry", "pubmed_last_scraped_date.txt"), "a+") as f:
        #     try:
        #         last_scraped_date = f.read()
        #         if not last_scraped_date:
        #             last_scraped_date = "1900/01/01"
        #     except FileNotFoundError:
        #         last_scraped_date = "1900/01/01"

        # return datetime.strptime(last_scraped_date, "%Y/%m/%d")

    def query(
        self,
        older_date=None,
        newer_date=None,
        max_results=-1,
    ):
        # 1. Normalise the input dates to datetime objects (YYYY/MM/DD)
        if older_date is None:
            older_date = self.get_last_scraped_date()

        if isinstance(older_date, str):
            older_date = datetime.strptime(older_date, "%Y/%m/%d")

        elif isinstance(older_date, datetime) is False:
            # convert a bare date object, if one is passed
            older_date = datetime.combine(older_date, datetime.min.time())

        if newer_date is None:
            newer_date = datetime.now() - timedelta(days=2)
        elif isinstance(newer_date, str):
            newer_date = datetime.strptime(newer_date, "%Y/%m/%d")
        elif isinstance(newer_date, datetime) is False:
            newer_date = datetime.combine(newer_date, datetime.min.time())

        if newer_date < older_date:
            raise ValueError("newer_date must be the same as or later than older_date")

        # 2. Loop day-by-day (newest → oldest) to stay well below the 10 000-record retstart cap
        total_days = (newer_date.date() - older_date.date()).days
        for offset in range(total_days, -1, -1):  # reversed range
            day = older_date + timedelta(days=offset)
            day_str = day.strftime("%Y-%m-%d")  # Use dash for file naming
            if self.data_folder and self.jsonl_exists(day_str):
                print(f"Skipping {day_str}, data already present.")
                continue
            query_str = f'{self._query} AND ("{day.strftime("%Y/%m/%d")}"[CRDT] : "{day.strftime("%Y/%m/%d")}"[CRDT])'
            max_retries = 4
            backoff_factor = 4
            for retry in range(max_retries):
                try:
                    # Change to use instance pubmed if available
                    for paper in self.pubmed.query(query_str, max_results):
                        yield paper, day_str
                    break  # If the query succeeds, we break out of the loop
                except requests.exceptions.ConnectionError as e:
                    if retry == max_retries - 1:  # If this was the last retry
                        print(f"Connection error occurred: {e}. Skipping")
                        raise  # Re-raise the last exception
                    else:
                        print(f"Connection error occurred: {e}. Attempting again....")
                        time.sleep(backoff_factor * (2**retry))  # Exponential backoff
                except requests.exceptions.RequestException as e:
                    print(f"An error occurred: {e}")
                    break

    @classmethod
    def query_doi(self, doi, max_results=10):
        if isinstance(doi, list):
            max_results = 1000
            _query = " OR ".join(doi)
            # print(_query)
        else:
            _query = doi
        max_retries = 4
        backoff_factor = 4
        for retry in range(max_retries):
            try:
                yield from self.pubmed.query(_query, max_results)
                break  # If the query succeeds, we break out of the loop
            except requests.exceptions.ConnectionError as e:
                if retry == max_retries - 1:  # If this was the last retry
                    print(f"Connection error occurred: {e}. Skipping")
                    raise  # Re-raise the last exception
                else:
                    print(f"Connection error occurred: {e}. Attempting again....")
                    time.sleep(backoff_factor * (2**retry))  # Exponential backoff
            except requests.exceptions.RequestException as e:
                # You can catch other exceptions here as well
                print(f"An error occurred: {e}")
                break

    def jsonl_exists(self, pub_date):
        """
        Checks if a JSONL file for the given publication date exists in the year subfolder under save_folder.
        pub_date: str in 'YYYY-MM-DD' or 'YYYY/MM/DD' or 'YYYY/MM/DD HH:MM:SS' format
        Returns True if the file exists, False otherwise.
        """
        # Normalize date string to 'YYYY-MM-DD'
        date_str = str(pub_date).replace("/", "-").split()[0]
        year = date_str[:4]
        jsonl_path = os.path.join(self.data_folder, year, f"{date_str}.jsonl")
        return os.path.exists(jsonl_path)


if __name__ == "__main__":
    older_date = "2020/01/01"
    newer_date = "2020/01/05"
    pubmed_api = PubMedAPIQuery()
    results = pubmed_api.query(older_date=older_date, newer_date=newer_date)

    for n in results:
        print(n.doi)
