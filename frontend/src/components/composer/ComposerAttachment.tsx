import type { ReactNode } from "react";
import { File, X } from "lucide-react";

import { Button } from "@/components/ui/button";
import { MiddleTruncate } from "@/components/ui/middle-truncate";
import { Progress } from "@/components/ui/progress";

/** One file, dataset or note that goes with this message, and a cross to take it off. */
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
  /** Left out while the file is on its way up. */
  onRemove?: () => void;
}) {
  return (
    <div className="flex h-(--control-in) max-w-full min-w-0 items-center gap-2 rounded-(--corner-in) bg-(--fill-1) pl-2 text-caption text-ink-secondary not-has-[button]:pr-2 [&>svg]:size-4 [&>svg]:shrink-0">
      {image ? (
        <img
          src={image.src}
          alt=""
          loading="lazy"
          onError={image.onError}
          className="-ml-1 size-5 shrink-0 rounded-mark object-cover"
        />
      ) : (
        icon
      )}
      <MiddleTruncate className="max-w-[32ch] text-foreground">{name}</MiddleTruncate>
      {detail ? <span className="shrink-0 whitespace-nowrap tabular-nums">{detail}</span> : null}
      {onRemove ? (
        <Button
          type="button"
          variant="ghost"
          size="icon-sm"
          className="max-md:w-(--control-lg)"
          aria-label={removeLabel}
          onClick={onRemove}
        >
          <X aria-hidden="true" />
        </Button>
      ) : null}
    </div>
  );
}

export function ComposerAttachmentGroup({
  label,
  labelShown = false,
  action,
  uploadPercent,
  children,
}: {
  label: string;
  /** Files say what will become of them. A note already looks like one. */
  labelShown?: boolean;
  action?: { label: string; onClick: () => void };
  /** While these files are being sent. */
  uploadPercent?: number;
  children: ReactNode;
}) {
  return (
    <div className="composer-attachments" role="group" aria-label={label}>
      {children}
      {labelShown && uploadPercent === undefined ? (
        <span className="self-center text-caption text-muted-foreground" aria-hidden="true">
          {label}
        </span>
      ) : null}
      {action ? (
        <Button
          type="button"
          variant="ghost"
          size="sm"
          className="text-muted-foreground"
          onClick={action.onClick}
        >
          {action.label}
        </Button>
      ) : null}
      {uploadPercent === undefined ? null : (
        <Progress
          yours
          className="w-full text-caption"
          label="Uploading"
          detail={`${uploadPercent}%`}
          value={uploadPercent}
        />
      )}
    </div>
  );
}
