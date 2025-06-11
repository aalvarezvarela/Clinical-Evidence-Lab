import os
from pymed.api import PubMed

from datetime import timedelta
from datetime import datetime
import requests
# from constants.JOURNALS import JOURNALS

import time

class PubMedAPIQuery:  
    pubmed = PubMed(tool="MyTool", email="adrian_3091@hotmail.com")
    my_api_key = '8ae84e14750ca15c7680a399302a5b0ecf08'
    pubmed.parameters.update({'api_key': my_api_key})
    _query = '(randomized controlled trial[pt] OR controlled clinical trial[pt] OR ((randomized[tiab] OR randomised[tiab]) AND controlled[tiab] AND trial[tiab]) OR therapy/broad[filter] OR diagnosis/broad[filter] OR etiology/broad[filter] OR prognosis/broad[filter] OR clinical prediction guides/broad[filter] ) AND Humans[mh] NOT (Animals[mh] NOT Humans[mh]) NOT (Review[pt] OR Systematic Review[pt])'

    def __init__(self):
        pass
        # self._query += f' AND ("{self.older_date}"[Date - Create] : "{self.newer_date}"[Date - Create])'

    @staticmethod
    def get_last_scraped_date():
        # Check in the folder ../../registry if there is a file called pubmed_last_scraped_date.txt with a date in the
        # format YYYY/MM/DD and return it, and if it doesn't exist, return the date 1900/01/01
        with open(os.path.join('registry', 'pubmed_last_scraped_date.txt'), 'a+') as f:
            try:
                last_scraped_date = f.read()
                if not last_scraped_date:
                    last_scraped_date = '1900/01/01'
            except FileNotFoundError:
                last_scraped_date = '1900/01/01'

        return datetime.strptime(last_scraped_date, '%Y/%m/%d')

    @classmethod
    def query(cls, older_date=None, newer_date=None, max_results=-1):
        # 1. Normalise the input dates to datetime objects (YYYY/MM/DD)
        if older_date is None:
            older_date = cls.get_last_scraped_date()

        if isinstance(older_date, str):
            older_date = datetime.strptime(older_date, "%Y/%m/%d")
        elif isinstance(older_date, datetime) is False:
            # convert a bare date object, if one is passed
            older_date = datetime.combine(older_date, datetime.min.time())

        if newer_date is None:
            newer_date = datetime.now()
        elif isinstance(newer_date, str):
            newer_date = datetime.strptime(newer_date, "%Y/%m/%d")
        elif isinstance(newer_date, datetime) is False:
            newer_date = datetime.combine(newer_date, datetime.min.time())

        if newer_date < older_date:
            raise ValueError("newer_date must be the same as or later than older_date")

        # 2. Loop day-by-day (newest → oldest) to stay well below the 10 000-record retstart cap
        total_days = (newer_date.date() - older_date.date()).days
        for offset in range(total_days, -1, -1):          # reversed range
            day = older_date + timedelta(days=offset)
            day_str = day.strftime("%Y/%m/%d")            # PubMed-friendly
            query_str = (
                f'{cls._query} AND ("{day_str}"[CRDT] : "{day_str}"[CRDT])'
            )
            print(query_str)
            
            max_retries = 4
            backoff_factor = 4
            for retry in range(max_retries):
                try:
                    # I'm assuming `cls.pubmed.query` is the method that might raise the ConnectionError
                    yield from cls.pubmed.query(query_str, max_results)
                    break  # If the query succeeds, we break out of the loop
                except requests.exceptions.ConnectionError as e:
                    if retry == max_retries - 1:  # If this was the last retry
                        print(f"Connection error occurred: {e}. Skipping")
                        raise  # Re-raise the last exception
                    else:
                        print(f"Connection error occurred: {e}. Attempting again....")
                        time.sleep(backoff_factor * (2 ** retry))  # Exponential backoff
                except requests.exceptions.RequestException as e: 
                    # You can catch other exceptions here as well
                    print(f"An error occurred: {e}")
                    break
    @classmethod
    def query_doi(cls,doi,max_results=10):        
        if isinstance(doi,list):
            max_results=1000
            _query = ' OR '.join(doi)
            # print(_query)
        else:
            _query = doi
        max_retries = 4
        backoff_factor = 4
        for retry in range(max_retries):
            try:
                # I'm assuming `cls.pubmed.query` is the method that might raise the ConnectionError
                yield from cls.pubmed.query(_query, max_results)
                break  # If the query succeeds, we break out of the loop
            except requests.exceptions.ConnectionError as e:
                if retry == max_retries - 1:  # If this was the last retry
                    print(f"Connection error occurred: {e}. Skipping")
                    raise  # Re-raise the last exception
                else:
                    print(f"Connection error occurred: {e}. Attempting again....")
                    time.sleep(backoff_factor * (2 ** retry))  # Exponential backoff
            except requests.exceptions.RequestException as e: 
                # You can catch other exceptions here as well
                print(f"An error occurred: {e}")
                break   
            
            
if __name__ == '__main__':
    older_date = '2020/01/01'
    newer_date = '2020/01/05'
    pubmed_api = PubMedAPIQuery()
    results = pubmed_api.query(older_date=older_date,newer_date = newer_date )

    results_list = list(results)
    for n in results_list:
        print(n.abstract)
    len(results_list)