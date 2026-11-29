"""Structured full text for included papers: PMCID (OpenAlex, else the NCBI ID converter, else Europe PMC's own
search by DOI) → Europe PMC JATS XML → data/xml/<paper_id>.xml. Ingest uses that XML when the manifest says
text_source "xml". Also Unpaywall's open-access PDF links by DOI, the PDF fallback after OpenAlex's own links.

Saved XML is reused, never re-downloaded. No service here needs a key. The contact email goes to NCBI, as the
PubMed calls already send it, and to Unpaywall, which requires it; errors name the service and status only, never
a URL, query or header.
"""
import re
import time
from pathlib import Path

import requests

from . import config, jats

IDCONV = "https://pmc.ncbi.nlm.nih.gov/tools/idconv/api/v1/articles/"
EUROPEPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"
EUROPEPMC_SEARCH = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
UNPAYWALL = "https://api.unpaywall.org/v2/{doi}"
HEADERS = {"User-Agent": "ScienceFit/0.2 (research RAG)"}
PMCID = re.compile(r"PMC\d+", re.I)


def bare_doi(doi: str | None) -> str:
    """"10.1/x" from a DOI or a doi.org URL, lowercased; "" if there's none."""
    return re.sub(r"^https?://(?:dx\.)?doi\.org/", "", (doi or "").strip(), flags=re.I).lower()


def pmcid_of(value: str | None) -> str | None:
    """"PMC1234567" from an ID or an OpenAlex/NCBI URL; None if there's none."""
    m = PMCID.search(value or "")
    return m.group(0).upper() if m else None


class FullTextClient:
    def __init__(self, email: str = config.OPENALEX_MAILTO, session: requests.Session | None = None,
                 delay: float = 0.4):
        self.session = session or requests.Session()
        self.session.headers.update(HEADERS)
        self.email, self.delay = email, delay
        self.last_hit = -float("inf")

    def find_pmcid(self, pmid: str | None, doi: str | None) -> str | None:
        """NCBI ID converter, by PMID first, then DOI; then Europe PMC's search by DOI."""
        return self._idconv(pmid, doi) or self.europepmc_pmcid(doi)

    def europepmc_pmcid(self, doi: str | None) -> str | None:
        """Europe PMC's own index by DOI: it knows some PMCIDs the ID converter doesn't."""
        if not (doi := bare_doi(doi)):
            return None
        r = self._get("Europe PMC search", EUROPEPMC_SEARCH,
                      {"query": f'DOI:"{doi}"', "format": "json", "resultType": "lite", "pageSize": 5})
        try:
            results = (r.json().get("resultList") or {}).get("result", []) if r is not None else []
        except ValueError:
            raise RuntimeError("Europe PMC search response is not JSON") from None
        return next((pmcid_of(x.get("pmcid")) for x in results
                     if pmcid_of(x.get("pmcid")) and bare_doi(x.get("doi")) == doi), None)

    def unpaywall_pdfs(self, doi: str | None) -> list[str]:
        """Open-access PDF links Unpaywall knows for a DOI, best first. Needs a contact email; none without one."""
        if not (doi := bare_doi(doi)) or not self.email:
            return []
        r = self._get("Unpaywall", UNPAYWALL.format(doi=doi), {"email": self.email})
        try:
            data = r.json() if r is not None else {}
        except ValueError:
            raise RuntimeError("Unpaywall response is not JSON") from None
        locations = [data.get("best_oa_location") or {}, *(data.get("oa_locations") or [])]
        return list(dict.fromkeys(u for loc in locations if (u := (loc or {}).get("url_for_pdf"))))

    def _idconv(self, pmid: str | None, doi: str | None) -> str | None:
        for value in (pmid, bare_doi(doi)):
            if not value:
                continue
            params = {"ids": value, "format": "json", "tool": "ScienceFit", **({"email": self.email} if self.email else {})}
            r = self._get("NCBI ID converter", IDCONV, params)
            try:
                records = r.json().get("records", []) if r is not None else []
            except ValueError:
                raise RuntimeError("NCBI ID converter response is not JSON") from None
            found = next((pmcid_of(x.get("pmcid")) for x in records if pmcid_of(x.get("pmcid"))), None)
            if found:
                return found
        return None

    def full_text(self, pmcid: str) -> bytes | None:
        """Europe PMC JATS XML, or None when Europe PMC has no open-access full text for it (HTTP 404)."""
        r = self._get("Europe PMC", EUROPEPMC.format(pmcid=pmcid), {})
        return r.content if r is not None else None

    def _get(self, service: str, url: str, params: dict, retries: int = 4) -> requests.Response | None:
        """200 → response; 404 → None; anything else after retries → RuntimeError naming service and status."""
        for attempt in range(retries):
            time.sleep(max(0.0, self.delay - (time.monotonic() - self.last_hit)))
            self.last_hit = time.monotonic()
            try:
                r = self.session.get(url, params=params, timeout=60)
            except (requests.RequestException, ValueError) as e:
                raise RuntimeError(f"{service} request failed ({type(e).__name__})") from None
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(self.delay and 2 ** attempt)
                continue
            if r.status_code == 404:
                return None
            if r.status_code == 200:
                return r
            break
        raise RuntimeError(f"{service} HTTP {r.status_code}")


def attach_xml(records: list[dict], client: FullTextClient, xml_dir: Path = config.XML_DIR) -> None:
    """Set pmcid, text_source ("xml" or "pdf") and xml_note (why not XML) on each included record, in place.
    A saved, usable XML file is reused without any request. Network errors raise, so the caller keeps the old
    manifest. Excluded records are left as they are."""
    xml_dir.mkdir(parents=True, exist_ok=True)
    for r in records:
        if not r.get("included"):
            continue
        path = xml_dir / f"{r['paper_id']}.xml"
        if path.is_file() and jats.check(path.read_bytes()) is None:
            r.update(text_source="xml", xml_note=None)
            continue
        r["pmcid"] = pmcid_of(r.get("pmcid")) or client.find_pmcid(r.get("pmid"), r.get("doi"))
        if not r["pmcid"]:
            r.update(text_source="pdf", xml_note="no PMCID")
            continue
        xml = client.full_text(r["pmcid"])
        problem = "no open-access full text in Europe PMC" if xml is None else jats.check(xml)
        if problem:
            r.update(text_source="pdf", xml_note=problem)
            continue
        path.write_bytes(xml)
        r.update(text_source="xml", xml_note=None)
