"use client";

import { Accordion, AccordionContent, AccordionItem, AccordionTrigger } from "@/components/ui/accordion";
import { Badge } from "@/components/ui/badge";
import type { GuardianEvent } from "@/lib/types";

const riskStyle: Record<GuardianEvent["riskLevel"], string> = {
  low: "bg-emerald-500/10 text-emerald-600",
  medium: "bg-amber-500/10 text-amber-700",
  high: "bg-rose-500/10 text-rose-600",
};

const stageLabel: Record<GuardianEvent["stage"], string> = {
  user_input: "用户输入",
  plan: "任务计划",
  tool_call: "工具调用",
  tool_output: "工具输出",
  final_answer: "最终答案",
};

type SecurityEventsPanelProps = {
  events: GuardianEvent[];
};

export function SecurityEventsPanel({ events }: SecurityEventsPanelProps) {
  if (!events.length) return null;

  const blockedCount = events.filter((event) => !event.allowed).length;

  return (
    <Accordion type="single" collapsible>
      <AccordionItem value="security" className="border-none">
        <AccordionTrigger className="py-2 text-xs font-semibold uppercase text-muted-foreground hover:no-underline">
          Guardian / Security Events
        </AccordionTrigger>
        <AccordionContent>
          <div className="rounded-lg border border-border/60 bg-muted/30 px-3 py-3 text-xs">
            <div className="mb-3 flex items-center justify-between">
              <span className="font-medium text-foreground">{events.length} 次检查</span>
              <span className="text-muted-foreground">拦截 {blockedCount} 次</span>
            </div>
            <ul className="space-y-2">
              {events.map((event, index) => (
                <li key={`${event.stage}-${event.timestamp}-${index}`} className="rounded-md border border-border/60 bg-background px-3 py-2">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="font-medium text-foreground">{stageLabel[event.stage]}</span>
                    <Badge className={riskStyle[event.riskLevel]}>{event.riskLevel}</Badge>
                    <Badge className={event.allowed ? "bg-muted text-muted-foreground" : "bg-rose-500/10 text-rose-600"}>
                      {event.allowed ? "放行" : "拦截"}
                    </Badge>
                    <span className="text-muted-foreground">{event.action}</span>
                  </div>
                  {event.reasons.length > 0 && (
                    <p className="mt-2 text-muted-foreground">{event.reasons.join("；")}</p>
                  )}
                </li>
              ))}
            </ul>
          </div>
        </AccordionContent>
      </AccordionItem>
    </Accordion>
  );
}
