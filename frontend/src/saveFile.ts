// Something the page made, kept as a file by whoever pressed the button. Its name says what it is and the day, and nothing
// anyone typed: a pool's name may have come out of a file someone else made.
export function dated(what: string, ending: string, now = new Date()): string {
  const two = (n: number) => String(n).padStart(2, "0");
  return `fjotur-${what}-${now.getFullYear()}-${two(now.getMonth() + 1)}-${two(now.getDate())}.${ending}`;
}

export function saveFile(content: Blob, name: string) {
  const at = URL.createObjectURL(content);
  Object.assign(document.createElement("a"), { href: at, download: name }).click();
  setTimeout(() => URL.revokeObjectURL(at), 60_000);
}
