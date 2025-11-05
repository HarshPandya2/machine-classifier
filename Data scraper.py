from icrawler.builtin import GoogleImageCrawler, BingImageCrawler
import os
import logging
import time

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def scrape_images(keyword, max_num=150, out_dir=r'E:\ML Dataset'):
    folder_name = keyword.replace(" ", "_").lower()
    save_path = os.path.join(out_dir, folder_name)
    os.makedirs(save_path, exist_ok=True)
    
    # Configure Google crawler
    google_crawler = GoogleImageCrawler(
        feeder_threads=1,
        parser_threads=2,
        downloader_threads=4,
        storage={'root_dir': save_path}
    )
    
    filters = {
        'type': 'photo',
        'size': 'medium',
        #'license': 'commercial,modify'
    }
    
    logging.info(f"Scraping {max_num} Google images for: {keyword}")
    for attempt in range(3):  # Retry up to 3 times
        try:
            google_crawler.crawl(
                keyword=keyword,
                max_num=max_num,
                min_size=(200, 200),
                max_size=None,
                filters=filters,
                file_idx_offset='auto',
                overwrite=True
            )
            logging.info(f"Completed Google scraping for {keyword}")
            break
        except Exception as e:
            logging.error(f"Google attempt {attempt+1} failed for {keyword}: {e}")
            time.sleep(30)  # Wait 30 seconds before retrying
    
    # Configure Bing crawler
    bing_crawler = BingImageCrawler(
        feeder_threads=1,
        parser_threads=2,
        downloader_threads=4,
        storage={'root_dir': save_path}
    )
    
    logging.info(f"Scraping {max_num} Bing images for: {keyword}")
    for attempt in range(3):  # Retry up to 3 times
        try:
            bing_crawler.crawl(
                keyword=keyword,
                max_num=max_num,
                min_size=(200, 200),
                max_size=None,
                file_idx_offset='auto',
                overwrite=True
            )
            logging.info(f"Completed Bing scraping for {keyword}")
            break
        except Exception as e:
            logging.error(f"Bing attempt {attempt+1} failed for {keyword}: {e}")
            time.sleep(30)
    
    time.sleep(10)  # Pause between keywords

# Multiple keywords for each machine
machine_keywords = {
    'CNC machine': ['CNC machine', 'CNC router', 'CNC milling machine', 'CNC lathe'],
    'Lathe machine': ['Lathe machine', 'Metal lathe', 'Wood lathe', 'CNC lathe'],
    'Hydraulic press machine': ['Hydraulic press', 'Shop press', 'Hydraulic shop press'],
    '3D printer': ['3D printer', 'FDM printer', 'SLA printer', '3D printing machine']
}

# Start scraping
for machine, keywords in machine_keywords.items():
    for keyword in keywords:
        scrape_images(keyword, max_num=150, out_dir=r'E:\ML Dataset')