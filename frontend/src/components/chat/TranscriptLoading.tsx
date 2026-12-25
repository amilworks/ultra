import { Loading } from "@/components/ui/loading";
import { Skeleton } from "@/components/ui/skeleton";
import { cn } from "@/lib/utils";

/* A chat on its way: two turns at the places a question, its run line and its answer will take. */
const TURNS = [
  { question: "w-[39%]", answer: ["w-[97%]", "w-[93%]", "w-[58%]"] },
  { question: "w-[46%]", answer: ["w-[95%]", "w-[98%]", "w-[71%]"] },
];

export function TranscriptLoading() {
  return (
    <Loading label="Loading chat…" className="chat-width-frame mx-auto">
      {TURNS.map(({ question, answer }, index) => (
        <div key={question} className="contents">
          <Skeleton
            className={cn("h-10.5 self-end rounded-panel bg-sunk", question, index > 0 && "mt-8")}
          />
          <Skeleton className="mt-8 h-3 w-33" />
          {answer.map((width) => (
            <Skeleton key={width} className={cn("h-3.5", width)} />
          ))}
        </div>
      ))}
    </Loading>
  );
}
