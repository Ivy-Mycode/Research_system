"use client";

import { Accordion, AccordionContent, AccordionItem, AccordionTrigger } from "@/components/ui/accordion";
import { Badge } from "@/components/ui/badge";
import type { MemoryHit } from "@/lib/types";

type MemoryHitPanelProps = {
  memoryHits: MemoryHit[];
  open: boolean;
  onToggle: (open: boolean) => void;
};

export function MemoryHitPanel({ memoryHits, open, onToggle }: MemoryHitPanelProps) {
  const items = memoryHits ?? [];
  if (!items.length) return null;

  return (
    <Accordion
      type="single"
      collapsible
      value={open ? "memory" : ""}
      onValueChange={(value) => onToggle(value === "memory")}
    >
      <AccordionItem value="memory" className="border-none">
        <AccordionTrigger className="py-2 text-xs font-semibold uppercase text-muted-foreground hover:no-underline">
          Memory 命中
        </AccordionTrigger>
        <AccordionContent>
          <div className="space-y-3 rounded-2xl border border-border/60 bg-background/80 p-4 shadow-sm">
            <div className="flex items-center justify-between">
              <p className="text-sm font-semibold">本轮召回的记忆</p>
              <span className="text-xs text-muted-foreground">{items.length} 条</span>
            </div>
            <ul className="space-y-3 text-sm">
              {items.map((item) => (
                <li key={item.memoryId} className="rounded-xl border border-border/60 bg-muted/20 px-3 py-3">
                  <div className="flex flex-wrap items-center gap-2">
                    <Badge variant="secondary">{item.memoryType}</Badge>
                    <span className="text-xs text-muted-foreground">{item.source}</span>
                    <span className="text-xs text-muted-foreground">
                      confidence {item.confidence.toFixed(2)}
                    </span>
                  </div>
                  <p className="mt-2 text-sm leading-6 text-foreground">{item.content}</p>
                </li>
              ))}
            </ul>
          </div>
        </AccordionContent>
      </AccordionItem>
    </Accordion>
  );
}
