import { ApiError } from "../api";

export function errorMessage(error: unknown): string {
  if (error instanceof ApiError) {
    if (Array.isArray(error.detail)) {
      return error.detail.map((item) => item.msg ?? JSON.stringify(item)).join("\n");
    }
    return typeof error.detail === "string" ? error.detail : JSON.stringify(error.detail);
  }
  if (error instanceof Error) return error.message;
  return String(error);
}

export function validationMap(error: unknown): Record<string, string> {
  if (!(error instanceof ApiError) || !Array.isArray(error.detail)) return {};
  const out: Record<string, string> = {};
  for (const item of error.detail) {
    const loc = Array.isArray(item.loc) ? item.loc.filter((part: unknown) => part !== "body" && part !== "config") : [];
    if (loc.length >= 2) out[`${loc[0]}.${loc[1]}`] = item.msg;
  }
  return out;
}
