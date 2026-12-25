import { usePhoneForm } from "@/components/layout/ScreenHeader";
import { Loading } from "@/components/ui/loading";
import { Skeleton } from "@/components/ui/skeleton";

/* A screen on its way: the frame every screen shares, in shapes, so nothing jumps when it arrives. */
export function PanelLoadingState({ label }: { label: string }) {
  const isPhone = usePhoneForm();
  return (
    <Loading label={label} className="min-h-0 flex-1 gap-0 px-(--gutter)">
      {isPhone ? null : (
        <div className="flex h-(--head) items-center">
          <Skeleton className="h-5 w-32" />
        </div>
      )}
      <Skeleton className="mb-(--lead) h-(--control) w-full shrink-0 rounded-(--corner) max-md:mt-3" />
      <div className="grid gap-3 pb-4">
        <Skeleton className="h-3.5 w-2/5" />
        <Skeleton className="h-3.5 w-4/5" />
        <Skeleton className="h-3.5 w-3/5" />
      </div>
    </Loading>
  );
}
