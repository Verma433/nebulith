export const USER = /^[A-Za-z0-9._][A-Za-z0-9._-]*$/;
export const REMOTE_PATH = /^(~\/)?[A-Za-z0-9._/+-]+$/;
export const DEFAULT_WORK_DIR = "~/.nebulith";
export const MAX_CONCURRENT_RUNS = 64;

export function wholeNumber(text: string, min: number, max: number): boolean {
  const value = Number(text);
  return Number.isInteger(value) && value >= min && value <= max;
}
