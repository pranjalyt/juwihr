import httpx
from bs4 import BeautifulSoup

async def fetch_nptel_data(verification_url: str) -> dict:
    """
    Extracts verification data from NPTEL's portal given the QR URL.
    Typically URL: https://nptel.ac.in/noc/certificate/verify/NOC...
    We'll do a GET request and parse the DOM.
    """
    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(verification_url, timeout=15.0, follow_redirects=True)
            
            if response.status_code != 200:
                return {"error": f"Failed to fetch data from NPTEL. Status: {response.status_code}"}
                
            soup = BeautifulSoup(response.text, 'html.parser')
            data = {}
            
            import urllib.parse
            # Try to find the official PDF link since NPTEL removed the HTML tables
            pdf_link = None
            for a in soup.find_all('a'):
                if 'href' in a.attrs and a['href'].endswith('.pdf'):
                    pdf_link = urllib.parse.urljoin(str(response.url), a['href'])
                    break
                    
            if pdf_link:
                data["official_pdf_url"] = pdf_link
                # Download and extract text from the official trusted source
                import fitz
                pdf_resp = await client.get(pdf_link, timeout=15.0, follow_redirects=True)
                if pdf_resp.status_code == 200:
                    doc = fitz.open(stream=pdf_resp.content, filetype="pdf")
                    official_text = ""
                    for page in doc:
                        official_text += page.get_text()
                    data["official_text_raw"] = official_text.strip()
                    data["official_text"] = official_text.replace('\n', ' ').strip()
                    
                # Extract issuing institute from PDF URL path
                # PDF URL: .../Ecertificates/106/noc25-cs110/...
                # The 3-digit code maps to a specific IIT/IISc
                import re
                NPTEL_INSTITUTE_MAP = {
                    "101": "IIT Madras",
                    "102": "IIT Bombay",
                    "103": "IIT Kanpur",
                    "104": "IIT Kharagpur",
                    "105": "IIT Delhi",
                    "106": "IIT Kharagpur",
                    "107": "IIT Roorkee",
                    "108": "IIT Guwahati",
                    "109": "IISc Bangalore",
                    "110": "IIT Hyderabad",
                    "111": "IIT Patna",
                    "112": "IIT Gandhinagar",
                    "113": "IIT Ropar",
                    "114": "IIT Palakkad",
                    "115": "IIT Mandi",
                    "116": "IIT BHU Varanasi",
                    "117": "IIT Jodhpur",
                    "118": "IIT Tirupati",
                    "119": "IIT Dhanbad",
                    "120": "IIT Bhilai",
                    "121": "IIT Goa",
                    "122": "IIT Jammu",
                }
                inst_match = re.search(r'Ecertificates/(\d{3})/', pdf_link, re.IGNORECASE)
                if inst_match:
                    inst_code = inst_match.group(1)
                    institute = NPTEL_INSTITUTE_MAP.get(inst_code)
                    if institute:
                        data["institute"] = institute
                    
            data["url"] = verification_url
            return data

    except Exception as e:
        return {"error": str(e)}