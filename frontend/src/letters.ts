// The letters the page brings (the Geist faces in styles.css), in every weight it is drawn with.
export const WEIGHTS = [400, 500, 600, 700];

// Resolves once they are here, or after `atMost` ms: what is drawn then does not change its letters under the reader. A face
// that cannot be had holds nothing up: the computer's own letters stand in for it.
export async function lettersHere(fonts: Pick<FontFaceSet, "load">, family: string, atMost = 1000): Promise<void> {
  let late: ReturnType<typeof setTimeout> | undefined;
  await Promise.race([
    Promise.allSettled(WEIGHTS.map((weight) => fonts.load(`${weight} 16px ${family}`))),
    new Promise((done) => { late = setTimeout(done, atMost); }),
  ]);
  clearTimeout(late);
}
