// Turning a catalog report into what the person sends. Pure: the page shows the result and the person sends it.
import type { CatalogReport } from "./host";

// Where shared reports go. Null while the catalog has no terms (what is kept, by whom, for what, how it is removed):
// a public issue would tie a GitHub account to its machines with no consent first, so the page offers copying only.
// Setting it also takes .github/ISSUE_TEMPLATE/device-catalog.yml into publish.txt: the public repo has no form until then.
export const CATALOG_ISSUES: string | null = null;

// Browsers and GitHub turn away much longer addresses; past this the report is offered for copying instead.
export const MAX_URL = 8000;

export function shareText(report: CatalogReport, nickname: string): string {
  const name = nickname.trim().slice(0, 40);
  return JSON.stringify(name ? { ...report, nickname: name } : report, null, 2);
}

export function shareTitle(report: CatalogReport): string {
  const devices = report.devices.filter((d) => !d.helper).map((d) => d.model ?? d.kind).join(" + ");
  return `Device catalog: ${devices} · ${report.test.model.split("/").pop()}`;
}

// The issue form fills its `report` field from the address; null when there is no repo yet or the address is too long.
export function shareUrl(report: CatalogReport, nickname: string, base: string | null = CATALOG_ISSUES): string | null {
  if (!base) return null;
  const url = `${base}/new?template=device-catalog.yml&title=${encodeURIComponent(shareTitle(report))}&report=${encodeURIComponent(shareText(report, nickname))}`;
  return url.length <= MAX_URL ? url : null;
}
