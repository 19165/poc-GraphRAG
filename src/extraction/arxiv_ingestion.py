import arxiv
import os
import logging
from typing import List

from src.config import settings

# ตั้งค่า Logging เพื่อใช้ตรวจสอบการทำงาน (Monitoring) ของ Script เวลารันจริง
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def fetch_arxiv_papers(query: str, max_results: int = 5, output_dir: str = None) -> List[str]:
    """
    ฟังก์ชันสำหรับค้นหาและดาวน์โหลดเปเปอร์วิจัยจาก arXiv (Data Ingestion)
    และทำการบันทึกไฟล์ (Local Caching) เพื่อประหยัดเวลา/ลดการโหลดซ้ำในการรันครั้งถัดไป
    
    Args:
        query: เงื่อนไขการค้นหา (เช่น 'all:"LLM Agent"')
        max_results: จำนวนเปเปอร์สูงสุดที่ต้องการดึงมา
        output_dir: โฟลเดอร์ปลายทางสำหรับเก็บไฟล์
    """
    output_dir = output_dir or settings.data_dir
    # ตรวจสอบและสร้างโฟลเดอร์สำหรับเก็บไฟล์ หากยังไม่มี
    os.makedirs(output_dir, exist_ok=True)
    
    # สร้าง Client ของ arXiv สำหรับยิง API
    client = arxiv.Client()
    
    # ตั้งค่าพารามิเตอร์การค้นหา (เรียงตามวันที่ตีพิมพ์ล่าสุด)
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.SubmittedDate,
        sort_order=arxiv.SortOrder.Descending
    )
    
    downloaded_files = []
    
    # วนลูปนำผลลัพธ์การค้นหาทีละรายการมาดาวน์โหลด
    for result in client.results(search):
        # ใช้ Short ID เป็นชื่อไฟล์เพื่อความกระชับและไม่ซ้ำซ้อน (เช่น 2310.12345.pdf)
        filename = f"{result.get_short_id()}.pdf"
        pdf_path = os.path.join(output_dir, filename)
        
        # [Caching Logic] เช็คก่อนว่ามีไฟล์นี้อยู่ในเครื่องแล้วหรือยัง ถ้ามีแล้วให้ข้ามการโหลด
        if os.path.exists(pdf_path):
            logger.info(f"Cache hit: {pdf_path} already exists. Skipping download.")
            downloaded_files.append(pdf_path)
            continue
            
        logger.info(f"Downloading: {result.title} -> {pdf_path}")
        try:
            # ใช้ urllib ดึงข้อมูลจาก URL ของ PDF มาบันทึกลงไฟล์โดยตรง
            # (เนื่องจาก Library arxiv เวอร์ชั่นใหม่มีการปรับเปลี่ยน API ไม่ให้ดาวน์โหลด PDF ตรงๆ จาก object)
            import urllib.request
            urllib.request.urlretrieve(result.pdf_url, pdf_path)
        except Exception as e:
            logger.error(f"Failed to download {result.title}: {e}")
            
        downloaded_files.append(pdf_path)
        
    return downloaded_files

if __name__ == "__main__":
    # ใช้สำหรับทดสอบการทำงานของฟังก์ชัน โหลดเฉพาะ 5 เปเปอร์ล่าสุด
    fetch_arxiv_papers(query='all:"LLM Agent" OR all:"AI Agent"', max_results=5)
