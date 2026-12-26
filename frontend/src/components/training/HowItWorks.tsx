// The whole loop in the order it happens. The step above says only what comes next.

export function HowItWorks({ reviewPool = false }: { reviewPool?: boolean }) {
  return (
    <ol className="grid max-w-(--frame-reading) list-decimal gap-2 pl-5 text-body text-ink-secondary marker:text-muted-foreground">
      <li>
        {reviewPool
          ? "Complete each image, then check your reviews. Only boxes you confirmed and images you checked for misses are used."
          : "Sync your reviewed annotations from BisQue."}
      </li>
      <li>When there are enough new images you can ask for an update. Training never starts on its own.</li>
      <li>Every new version is compared with the current one on the same set of test images, which never changes.</li>
      <li>A version that does worse on any check isn’t used. The current one stays.</li>
      <li>A version that passes first answers 1 in 10 live requests.</li>
      <li>After that trial an admin can switch everyone to it, and can go back to the version before at any time.</li>
    </ol>
  );
}
