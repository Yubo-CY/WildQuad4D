import cv2
import json
import os
import random
import traceback
import subprocess
from time import time, sleep
from itertools import repeat
from dataclasses import dataclass
from multiprocessing import Pool, Value
from pytubefix import YouTube, Search
from pytubefix.cli import on_progress
from pytubefix.innertube import InnerTube
from pytubefix.exceptions import AgeRestrictedError
from selenium.webdriver import Chrome, ChromeOptions
from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait
from selenium.common.exceptions import StaleElementReferenceException

from pipeline_database import Database, Status


class YoutubeDownloader:
    """Downloader class for querying, scraping, and downloading videos given a search word"""
    def __init__(
        self, download_dir, db_path, category, verbose=True, max_retry=3, shuffle=True,
        scrape_method="selenium", max_video_per_category=None, num_processes=10, max_download=100,
        version=None
    ):

        self.category = category
        self.download_dir = download_dir
        self.max_retry = max_retry
        self.verbose = verbose
        self.db = Database(db_path=db_path, version=version)

        self.scrape_method = scrape_method
        self.selenium_driver = None
        self.wait = None
        if self.scrape_method == "selenium":
            options = ChromeOptions()
            options.add_argument('--headless')
            options.add_argument('--no-sandbox')
            options.add_argument('--disable-dev-shm-usage')
            self.selenium_driver = Chrome(options=options)
            self.wait = WebDriverWait(self.selenium_driver, 180)
        self.video_url_patterns = [
            "youtube.com/watch?v=",
            "youtube.com/shorts/"
        ]

        self.shuffle = shuffle
        self.max_video_per_category = max_video_per_category
        self.max_download = max_download
        self.num_processes = num_processes
        self.counter = Value('i', 0)
        self.init_database()
        os.makedirs(self.download_dir, exist_ok=True)
        if self.verbose:
            print(f"Downloading video to {self.download_dir} using {self.num_processes} processes")

    def init_database(self):
        self.db.make_video_table()

    @staticmethod
    def scrape_pytube(query):
        results = Search(query).results
        video_ids = [r.video_id for r in results]
        return video_ids

    def scrape_selenium(self, query):
        def get_id_from_url(url):
            if not url:
                return None
            id = None
            for pattern in self.video_url_patterns:
                idx = url.find(pattern)
                if idx >= 0:
                    id = url[idx + len(pattern):]
                    break
            if id is not None:
                for i, c in enumerate(id):
                    if c == '&':
                        return id[:i]
            return id
        video_ids = []
        self.selenium_driver.get(f"https://www.youtube.com/results?search_query={query.replace(' ', '+')}")
        self.wait.until(EC.presence_of_all_elements_located((By.ID, "thumbnail")))
        elements = self.selenium_driver.find_elements(By.TAG_NAME, 'a')
        for element in elements:
            retry = 0
            url = None
            while retry < self.max_retry:
                try:
                    url = element.get_attribute("href")
                    break
                except StaleElementReferenceException:
                    retry += 1
                    sleep(2)
            if url is None:
                continue
            id = get_id_from_url(url)
            if id is not None:
                video_ids.append(id)
        return video_ids

    def scrape(self, query):
        if self.scrape_method == "selenium":
            video_ids = self.scrape_selenium(query)
        elif self.scrape_method == "pytube":
            video_ids = self.scrape_pytube(query)
        else:
            raise NotImplementedError
        video_ids = list(set(video_ids))
        if self.verbose:
            print(f"Searching: {query}, found {len(video_ids)} videos")
        return video_ids

    @staticmethod
    def _download(video_id, query, download_dir, verbose=False):
        """
        Static method for multiprocessing download,
        downloaded video at download_dir/video_id/video_id.mp4
        """
        result = DownloadResult(
            video_id=video_id,
            query_text=query,
        )
        try:
            yt = YouTubeBypassAge(
                "https://youtube.com/watch?v="+video_id, on_progress_callback=on_progress, client="WEB"
            )
            streams = yt.streams.filter(
                type="video", file_extension="mp4", progressive=False,
                custom_filter_functions=[lambda s: not s.video_codec.startswith("av01")]
            ).order_by("resolution")
            stream = streams.last()
            num_frames = int(stream.fps * yt.length)
            download_path = os.path.join(download_dir, f"{video_id}.mp4")
            result.download_path = download_path
            result.fps = stream.fps
            result.duration = yt.length
            result.frames = num_frames
            result.title = yt.title
            result.keywords = json.dumps(yt.keywords)
            os.makedirs(download_dir, exist_ok=True)
            if verbose:
                print(
                    f"Downloading {video_id}: duration {yt.length}s (~{num_frames} frames), "
                    f"codec {stream.video_codec}, resolution {stream.resolution}",
                    flush=True
                )
            start = time()
            stream.download(
                output_path=download_dir,
                filename=f"{video_id}.mp4",
                filename_prefix=None,
                skip_existing=True,
                timeout=None,
                max_retries=3,
            )
            result.download_path = download_path
            print("Download path: ", download_path, flush=True)
            cap = cv2.VideoCapture(download_path)
            result.frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            result.fps = cap.get(cv2.CAP_PROP_FPS)
            result.duration = result.frames / result.fps
            cap.release()
            result.download_time = time() - start
            result.success = True
        except Exception as e:
            result.success = False
            result.reason = f"{type(e).__name__}: {str(e)}"
        return result

    def filter_existing_video(self, video_ids):
        """Filter all videos that are already accessed/downloaded/discarded in database"""
        filtered_video_ids = []
        for video_id in video_ids:
            status = self.db.get_video_status(video_id=video_id)
            if status is not None:
                print(f"{video_id} already accessed with status {status}", flush=True)
            else:
                filtered_video_ids.append(video_id)
        return filtered_video_ids

    def download(self, video_id_to_query):
        """Download video given video id with multiprocessing"""
        self.counter.value = 0
        pool = Pool(self.num_processes)
        video_ids = list(video_id_to_query.keys())
        video_ids = self.filter_existing_video(video_ids)
        if self.shuffle:
            random.shuffle(video_ids)
        if self.max_download:
            video_ids = video_ids[:self.max_download]
        if self.max_video_per_category:
            existing_videos = len(self.get_existing_video())
            if existing_videos >= self.max_video_per_category:
                video_ids = []
            else:
                video_ids = video_ids[:self.max_video_per_category - existing_videos]
            if self.verbose:
                print(
                    f"{existing_videos} videos already downloaded for {self.category}, "
                    f"downloading {len(video_ids)} more videos", flush=True
                )
        queries = [video_id_to_query[video_id] for video_id in video_ids]
        results = []
        args = zip(video_ids, queries, repeat(self.download_dir), repeat(self.verbose))
        callback = lambda result: self.on_complete(
            result, self.category, counter=self.counter, total=len(video_ids), db=self.db
        )

        for arg in args:
            result = pool.apply_async(self._download, arg, callback=callback)
            results.append(result)
        pool.close()
        pool.join()
        if self.verbose:
            print(f"\nDownloaded {self.counter.value}/{len(video_ids)} videos", flush=True)
        video_paths = [result.get().download_path for result in results if result.get().success]
        return video_paths

    @staticmethod
    def on_complete(result, category, counter, total, db):
        """Static callback to update download progress and database"""
        if result.success:
            with counter.get_lock():
                counter.value += 1
                print(
                    f"Downloaded {result.video_id} ({counter.value}/{total}) in {result.download_time:.2f}s",
                    flush=True
                )
            db.insert_video(
                result.video_id, category, video_path=result.download_path, duration=result.duration, fps=result.fps,
                frames=result.frames, title=result.title, keywords=result.keywords, query_text=result.query_text
            )
        else:




            print(f"Unable to download {result.video_id} due to {result.reason}", flush=True)
            subprocess.run(["rm", "-rf", result.download_path])

    def get_existing_video(self):
        """Get all existing videos of self.category in database"""
        condition = (
            f"category='{self.category}' and "
            f"(status='{Status.DOWNLOADED}' or status='{Status.PROCESSING}' or status='{Status.PROCESSED}')"
        )
        videos = self.db.get_all_videos(condition=condition)
        return videos

    def run(self):
        """Run category search and download"""
        if self.max_video_per_category:
            existing_videos = len(self.get_existing_video())
            if existing_videos >= self.max_video_per_category:
                print(f"{existing_videos} videos already downloaded for {self.category}, skipping", flush=True)
                return []
        video_id_to_query = {}
        try:
            video_ids = self.scrape(self.category)
            for video_id in video_ids:
                video_id_to_query[video_id] = self.category
        except Exception as e:
            print(f"Error scraping {self.category}: {e}", flush=True)
            traceback.print_exc()
        video_paths = self.download(video_id_to_query)
        return video_paths


class YouTubeBypassAge(YouTube):
    """Custom YouTube stream class that bypass the age restriction when accessing videos"""
    def bypass_age_gate(self):
        innertube = InnerTube(
            client="ANDROID_CREATOR",
            use_oauth=self.use_oauth,
            allow_cache=self.allow_oauth_cache
        )
        innertube_response = innertube.player(self.video_id)
        playability_status = innertube_response['playabilityStatus'].get('status', None)
        if playability_status == 'UNPLAYABLE':
            raise AgeRestrictedError(self.video_id)
        self._vid_info = innertube_response


@dataclass
class DownloadResult:
    """Multiprocess pickleable data class for storing and download result information"""
    video_id: str
    query_text: str
    duration: float = None
    fps: float = None
    frames: int = None
    title: str = None
    keywords: str = None
    download_path: str = None
    success: bool = None
    reason: str = None
