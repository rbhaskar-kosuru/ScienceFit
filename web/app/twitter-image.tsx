import { SHARE_ALT, SHARE_SIZE, shareImage } from "@/lib/shareImage";

export const alt = SHARE_ALT;
export const size = SHARE_SIZE;
export const contentType = "image/png";

export default function TwitterImage() {
  return shareImage();
}
