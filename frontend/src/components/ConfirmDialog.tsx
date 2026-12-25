import { memo, type ReactNode } from "react";

import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";

type ConfirmDialogProps = {
  open: boolean;
  /** The title, as the question it asks: “Delete this conversation?” */
  question: string;
  /** Says what happens, in a line. */
  children: ReactNode;
  /** Repeats the verb of the question. */
  confirmLabel: string;
  /** Names what staying means, when “Cancel” would be unclear. */
  cancelLabel?: string;
  /** Only for something that is gone afterwards. */
  destructive?: boolean;
  confirmDisabled?: boolean;
  onConfirm: () => void;
  /** Runs whenever the dialog closes, after `onConfirm` too. */
  onClose: () => void;
};

/* The words are held while the dialog fades out. By then the caller has let go of what they were about. */
const ConfirmWords = memo(
  function ConfirmWords({ question, children }: Pick<ConfirmDialogProps, "open" | "question" | "children">) {
    return (
      <AlertDialogHeader>
        <AlertDialogTitle>{question}</AlertDialogTitle>
        <AlertDialogDescription className="[overflow-wrap:anywhere]">{children}</AlertDialogDescription>
      </AlertDialogHeader>
    );
  },
  (_shown, next) => !next.open
);

export function ConfirmDialog({
  open,
  question,
  children,
  confirmLabel,
  cancelLabel = "Cancel",
  destructive = false,
  confirmDisabled = false,
  onConfirm,
  onClose,
}: ConfirmDialogProps) {
  return (
    <AlertDialog
      open={open}
      onOpenChange={(nextOpen) => {
        if (!nextOpen) {
          onClose();
        }
      }}
    >
      <AlertDialogContent>
        <ConfirmWords open={open} question={question}>
          {children}
        </ConfirmWords>
        <AlertDialogFooter>
          <AlertDialogCancel>{cancelLabel}</AlertDialogCancel>
          <AlertDialogAction
            variant={destructive ? "destructive" : "default"}
            disabled={confirmDisabled}
            onClick={onConfirm}
          >
            {confirmLabel}
          </AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  );
}
