import { Database, Sparkles } from "lucide-react";
import { Button } from "@/components/ui/button";

type TopBarProps = {
  onOpenKnowledge: () => void;
  knowledgeCount?: number;
};

export function TopBar({ onOpenKnowledge, knowledgeCount = 0 }: TopBarProps) {
  return (
    <div className="flex items-center justify-between border-b border-border/60 bg-background/70 px-5 py-4 backdrop-blur">
      <div className="flex items-center gap-3">
        <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-primary/10 text-primary">
          <span className="text-base">◎</span>
        </div>
        <div>
          <p className="text-sm font-semibold text-foreground">深度研究助手</p>
          <p className="text-xs text-muted-foreground">多步骤推理与工具调用助手</p>
        </div>
      </div>

      <div className="flex items-center gap-2">
        <Button variant="outline" size="sm" className="gap-2 rounded-full px-4" onClick={onOpenKnowledge}>
          <Database className="h-4 w-4" />
          知识库
          <span className="rounded-full bg-primary/10 px-2 py-0.5 text-[11px] font-semibold text-primary">
            {knowledgeCount}
          </span>
        </Button>
        <div className="hidden items-center gap-1 rounded-full border border-border/60 bg-muted/35 px-3 py-1.5 text-[11px] text-muted-foreground sm:flex">
          <Sparkles className="h-3.5 w-3.5" />
          RAG 已接入主流程
        </div>
      </div>
    </div>
  );
}
