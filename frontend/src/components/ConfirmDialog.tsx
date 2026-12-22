import type { ReactNode } from "react";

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
import { useReturnFocus } from "@/hooks/use-return-focus";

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
  const returnFocus = useReturnFocus();
  return (
    <AlertDialog
      open={open}
      onOpenChange={(nextOpen) => {
        if (!nextOpen) {
          onClose();
        }
      }}
    >
      <AlertDialogContent {...returnFocus}>
        <AlertDialogHeader>
          <AlertDialogTitle>{question}</AlertDialogTitle>
          <AlertDialogDescription className="[overflow-wrap:anywhere]">
            {children}
          </AlertDialogDescription>
        </AlertDialogHeader>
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
