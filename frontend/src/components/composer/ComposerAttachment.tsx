import type { ReactNode } from "react";
import { File, X } from "lucide-react";

/** Files, datasets, and notes share one unboxed row inside the writing well. */
export function ComposerAttachment({
  name,
  detail,
  icon = <File aria-hidden="true" />,
  image,
  removeLabel = `Remove ${name}`,
  onRemove,
}: {
  name: string;
  detail?: string;
  icon?: ReactNode;
  image?: { src: string; onError?: () => void };
  removeLabel?: string;
  onRemove: () => void;
}) {
  return (
    <div className="composer-attachment" title={detail ? `${name} · ${detail}` : name}>
      <span className="composer-attachment-icon">
        {image ? <img src={image.src} alt="" loading="lazy" onError={image.onError} /> : icon}
      </span>
      <span className="composer-attachment-name">{name}</span>
      {detail ? <span className="composer-attachment-detail">{detail}</span> : null}
      <button
        type="button"
        className="composer-attachment-remove"
        aria-label={removeLabel}
        onClick={onRemove}
      >
        <X aria-hidden="true" />
      </button>
    </div>
  );
}

export function ComposerAttachmentGroup({
  label,
  action,
  children,
}: {
  label: string;
  action?: { label: string; onClick: () => void };
  children: ReactNode;
}) {
  return (
    <div className="composer-attachment-group" role="group" aria-label={label}>
      {action ? (
        <div className="composer-attachment-heading">
          <span>{label}</span>
          <button type="button" className="composer-text-action" onClick={action.onClick}>
            {action.label}
          </button>
        </div>
      ) : null}
      <div className="composer-attachment-list">{children}</div>
    </div>
  );
}
