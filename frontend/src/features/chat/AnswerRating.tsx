import { ThumbsDown, ThumbsUp } from "lucide-react";
import { useId, useState } from "react";
import { Alert } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { useI18n } from "@/lib/i18n";
import type { Rating, RatingValue } from "./api";

export const MAX_RATING_COMMENT = 1000;

interface AnswerRatingProps {
  rating: Rating;
  /** Guarda la valoración; si falla, lanza. */
  onRate: (rating: Rating) => Promise<void>;
}

/** 👍/👎 de una respuesta. Con 👎 se puede contar qué falló; pulsar otra vez quita la valoración. */
export function AnswerRating({ rating, onRate }: AnswerRatingProps) {
  const { t } = useI18n();
  const commentId = useId();
  const [asking, setAsking] = useState(false);
  const [comment, setComment] = useState("");
  const [saving, setSaving] = useState(false);
  const [failed, setFailed] = useState(false);

  async function save(next: Rating): Promise<boolean> {
    setSaving(true);
    setFailed(false);
    try {
      await onRate(next);
      return true;
    } catch {
      setFailed(true);
      return false;
    } finally {
      setSaving(false);
    }
  }

  async function pick(value: RatingValue) {
    const next = rating.value === value ? null : value;
    if (await save({ value: next, comment: null })) {
      setAsking(next === "down");
      setComment("");
    }
  }

  return (
    <div className="flex flex-col gap-2">
      <div className="flex items-center gap-1" role="group" aria-label={t("chat.rateLabel")}>
        <Button
          variant={rating.value === "up" ? "secondary" : "ghost"}
          size="sm"
          aria-label={t("chat.rateUp")}
          aria-pressed={rating.value === "up"}
          disabled={saving}
          onClick={() => void pick("up")}
        >
          <ThumbsUp aria-hidden />
        </Button>
        <Button
          variant={rating.value === "down" ? "secondary" : "ghost"}
          size="sm"
          aria-label={t("chat.rateDown")}
          aria-pressed={rating.value === "down"}
          disabled={saving}
          onClick={() => void pick("down")}
        >
          <ThumbsDown aria-hidden />
        </Button>
        {rating.value !== null && !asking && (
          <span className="text-xs text-muted-foreground" role="status">
            {t("chat.rateThanks")}
          </span>
        )}
      </div>
      {asking && (
        <form
          className="flex flex-col gap-2"
          onSubmit={(event) => {
            event.preventDefault();
            void save({ value: "down", comment: comment.trim() || null }).then(
              (saved) => saved && setAsking(false),
            );
          }}
        >
          <label htmlFor={commentId} className="text-sm">
            {t("chat.rateCommentLabel")}
          </label>
          <Textarea
            id={commentId}
            value={comment}
            maxLength={MAX_RATING_COMMENT}
            rows={2}
            onChange={(event) => setComment(event.target.value)}
          />
          <Button type="submit" size="sm" className="self-start" disabled={saving}>
            {t("chat.rateCommentSend")}
          </Button>
        </form>
      )}
      {failed && (
        <Alert variant="error" className="text-sm">
          {t("chat.rateError")}
        </Alert>
      )}
    </div>
  );
}
