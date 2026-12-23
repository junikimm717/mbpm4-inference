import { useEffect } from "preact/hooks";

export function ImageLightbox({ src, onClose }) {
  useEffect(() => {
    if (!src) return;
    function onKey(e) {
      if (e.key === "Escape") onClose();
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [src, onClose]);

  if (!src) return null;
  return (
    <div class="img-lightbox" onClick={onClose}>
      <img src={src} alt="" />
    </div>
  );
}
