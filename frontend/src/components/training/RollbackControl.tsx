// The four confirmations. Going back is immediate and needs no comparison. Switching everyone without a check
// on a new survey needs a reason: it is asked for when the button is pressed, never by disabling the button.

import { useRef, useState } from "react";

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
import { Field } from "@/components/ui/field";
import { Textarea } from "@/components/ui/textarea";

export type TrainingDialogKind = "rollback" | "override" | "dismiss" | "freeze" | null;

export function TrainingDialogs({
  kind,
  targetVersionId,
  activeVersionId,
  goldDraftSummary,
  onConfirm,
  onClose,
}: {
  kind: TrainingDialogKind;
  targetVersionId: string;
  activeVersionId: string;
  goldDraftSummary: string;
  onConfirm: (kind: Exclude<TrainingDialogKind, null>, reason?: string) => void;
  onClose: () => void;
}) {
  const [reason, setReason] = useState("");
  const [reasonError, setReasonError] = useState(false);
  const reasonRef = useRef<HTMLTextAreaElement>(null);
  // The dialog has no button of its own, so it remembers what to give the focus back to.
  const opener = useRef<HTMLElement | null>(null);

  const close = () => {
    setReason("");
    setReasonError(false);
    onClose();
  };

  if (!kind) {
    return null;
  }

  const copy = {
    rollback: {
      title: `Go back to ${targetVersionId}?`,
      body: `It becomes the current version right away, and ${activeVersionId || "the current version"} is retired. The change is recorded in the audit log.`,
      confirm: "Roll back",
    },
    override: {
      title: "Switch everyone without a check on a new survey?",
      body: "This version was only measured on surveys it already knows and on live requests. How it does somewhere new isn’t known. The switch is recorded in the audit log.",
      confirm: "Switch everyone",
    },
    dismiss: {
      title: `Set ${targetVersionId} aside?`,
      body: "It won’t be used, and you can’t undo this. Your current version stays as it is. The decision is recorded in the audit log.",
      confirm: "Set aside",
    },
    freeze: {
      title: "Prepare the test images?",
      body: `${goldDraftSummary} Once prepared they never change, so every version is measured on the same images.`,
      confirm: "Prepare test images",
    },
  }[kind];

  return (
    <AlertDialog open onOpenChange={(open) => (!open ? close() : undefined)}>
      <AlertDialogContent
        className="[overflow-wrap:anywhere]"
        onOpenAutoFocus={() => {
          opener.current = document.activeElement as HTMLElement | null;
        }}
        onCloseAutoFocus={(event) => {
          event.preventDefault();
          opener.current?.focus();
        }}
      >
        <AlertDialogHeader>
          <AlertDialogTitle>{copy.title}</AlertDialogTitle>
          <AlertDialogDescription>{copy.body}</AlertDialogDescription>
        </AlertDialogHeader>
        {kind === "override" ? (
          <Field
            label="Why you’re switching anyway"
            htmlFor="training-override-reason"
            help="Kept in the audit log."
            error={reasonError ? "Write a reason first." : undefined}
          >
            <Textarea
              ref={reasonRef}
              id="training-override-reason"
              aria-describedby="training-override-reason-note"
              aria-invalid={reasonError}
              value={reason}
              onChange={(event) => {
                setReason(event.target.value);
                setReasonError(false);
              }}
            />
          </Field>
        ) : null}
        <AlertDialogFooter>
          <AlertDialogCancel>Cancel</AlertDialogCancel>
          <AlertDialogAction
            variant={kind === "dismiss" ? "destructive" : "default"}
            onClick={(event) => {
              if (kind === "override" && reason.trim() === "") {
                event.preventDefault();
                setReasonError(true);
                reasonRef.current?.focus();
                return;
              }
              onConfirm(kind, reason.trim() || undefined);
            }}
          >
            {copy.confirm}
          </AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  );
}
