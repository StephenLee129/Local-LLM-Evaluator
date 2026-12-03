# RAG Document Ingestion Fixtures

These files are representative real-world documents used to exercise the
document ingestion pipeline across supported formats.

They are test inputs, not application documentation or benchmark ground truth.
The integration tests should validate extraction, metadata, chunking, embedding,
and vector-store insertion without depending on exact document lengths or
fragile full-text snapshots.

## Fixtures and sources

| File | Format | Source |
|---|---|---|
| `rfc9110.txt` | TXT | [RFC 9110 — HTTP Semantics](https://www.rfc-editor.org/rfc/rfc9110.txt) |
| `github-license-doc.md` | Markdown | [GitHub Docs — Licensing a repository](https://github.com/github/docs/blob/main/content/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository.md) |
| `cybersecurity-framework-2.0.pdf` | PDF | [NIST Cybersecurity Framework 2.0](https://nvlpubs.nist.gov/nistpubs/CSWP/NIST.CSWP.29.pdf) |
| `cybersecurity-framework-1.1-core.xlsx` | XLSX | [NIST Cybersecurity Framework 1.1 Core](https://www.nist.gov/document/2018-04-16frameworkv11core1xlsx) |
| `noaa-climate-normals-sample.csv` | CSV | [NOAA NCEI Daily Climate Normals sample](https://www.ncei.noaa.gov/data/normals-daily/1991-2020/doc/Normals_DLY_1991-2020_sample.csv) |
| `sba-foia-officer-report-2017.docx` | DOCX | [SBA Chief FOIA Officer Report — 2017](https://legacy.sba.gov/document/report--chief-foia-officer-report) |

## Attribution and reuse notes

- **RFC 9110:** Preserve the copyright and license notices included in the
  RFC. The IETF Trust permits reproduction of complete RFCs.
- **GitHub Docs:** Documentation content in the GitHub Docs repository is
  licensed under Creative Commons Attribution 4.0 (CC BY 4.0).
- **NIST documents:** NIST states that its CSF publications are generally
  public domain in the United States. Credit NIST as the source. Copyright
  treatment may differ outside the United States.
- **NOAA data:** NOAA-produced environmental data is generally public domain
  in the United States. Credit NOAA/NCEI as the source.
- **SBA report:** SBA's website states that government information on
  SBA.gov is public domain and may be freely distributed with appropriate
  acknowledgement. SBA cautions that some materials contributed or licensed
  by third parties may remain protected. Review the document for such
  material before redistribution. See the
  [SBA reproduction policy](https://legacy.sba.gov/about-sba/open-government/about-sbagov-website/linking-policy).

These files are retained as downloaded. The test suite should not modify them.
