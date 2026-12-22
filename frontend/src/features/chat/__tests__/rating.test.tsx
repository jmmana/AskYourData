import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { I18nProvider } from "@/lib/i18n";
import { AnswerRating } from "../AnswerRating";
import { rateAnswer } from "../api";
import type { Rating } from "../api";
import { ratingsFromStored } from "../rebuild";

function Harness({ onRate }: { onRate: (rating: Rating) => Promise<void> }) {
  const [rating, setRating] = useState<Rating>({ value: null, comment: null });
  return (
    <I18nProvider>
      <AnswerRating
        rating={rating}
        onRate={async (next) => {
          await onRate(next);
          setRating(next);
        }}
      />
    </I18nProvider>
  );
}

const up = () => screen.getByRole("button", { name: "Respuesta correcta" });
const down = () => screen.getByRole("button", { name: "Respuesta incorrecta" });

describe("AnswerRating", () => {
  it("guarda 👍 y al pulsarlo otra vez la quita", async () => {
    const onRate = vi.fn().mockResolvedValue(undefined);
    render(<Harness onRate={onRate} />);

    await userEvent.click(up());
    expect(up()).toHaveAttribute("aria-pressed", "true");
    await userEvent.click(up());

    expect(onRate.mock.calls.map(([r]) => (r as Rating).value)).toEqual(["up", null]);
    expect(up()).toHaveAttribute("aria-pressed", "false");
  });

  it("con 👎 guarda enseguida y permite contar qué falló", async () => {
    const onRate = vi.fn().mockResolvedValue(undefined);
    render(<Harness onRate={onRate} />);

    await userEvent.click(down());
    expect(onRate).toHaveBeenLastCalledWith({ value: "down", comment: null });
    await userEvent.type(screen.getByLabelText(/Qué esperabas/), "Faltó Medellín");
    await userEvent.click(screen.getByRole("button", { name: "Enviar comentario" }));

    expect(onRate).toHaveBeenLastCalledWith({ value: "down", comment: "Faltó Medellín" });
    expect(screen.queryByLabelText(/Qué esperabas/)).not.toBeInTheDocument();
  });

  it("si no se guarda, avisa y no la marca", async () => {
    render(<Harness onRate={vi.fn().mockRejectedValue(new Error("red"))} />);

    await userEvent.click(up());

    expect(await screen.findByText(/No se pudo guardar/)).toBeInTheDocument();
    expect(up()).toHaveAttribute("aria-pressed", "false");
  });
});

describe("rateAnswer", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("usa la ruta y el cuerpo del contrato", async () => {
    const fetchMock = vi.fn().mockResolvedValue(new Response(null, { status: 204 }));
    vi.stubGlobal("fetch", fetchMock);

    await rateAnswer("c1", "t1", { value: "down", comment: "No" });

    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(url).toBe("/api/v1/conversations/c1/messages/t1/rating");
    expect(init.method).toBe("PUT");
    expect(JSON.parse(init.body as string)).toEqual({ rating: "down", comment: "No" });
  });
});

describe("ratingsFromStored", () => {
  it("toma solo las respuestas valoradas", () => {
    const base = { content: "", created_at: "2026-12-22T00:00:00Z" };
    expect(
      ratingsFromStored([
        { ...base, id: "u1", role: "user" },
        { ...base, id: "a1", role: "assistant", rating: "down", rating_comment: "No" },
        { ...base, id: "a2", role: "assistant", rating: null },
      ]),
    ).toEqual({ a1: { value: "down", comment: "No" } });
  });
});
