import asyncio
import json
import uuid
from pathlib import Path
from urllib.parse import urlparse

from playwright.async_api import TimeoutError as PlaywrightTimeoutError
from playwright.async_api import async_playwright


ROOT = Path(__file__).resolve().parents[3]
PROFILE_DIR = ROOT / ".browser_profile"
PERPLEXITY_HOSTS = {"www.perplexity.ai", "perplexity.ai"}
DOM_CAPTURE_DIR = ROOT / "data" / "captures" / "web_dom"


class PerplexityClient:
    def __init__(self) -> None:
        self._pw = None
        self._context = None
        self._page = None
        self._lock = asyncio.Lock()

    async def start(self) -> None:
        self._pw = await async_playwright().start()

        self._context = await self._pw.chromium.launch_persistent_context(
            user_data_dir=str(PROFILE_DIR),
            channel="chrome",
            headless=False,
            no_viewport=True,
            args=["--start-maximized"],
            permissions=["clipboard-read", "clipboard-write"],
        )

        pages = self._context.pages

        self._page = next(
            (
                page
                for page in pages
                if urlparse(page.url).netloc.lower() in PERPLEXITY_HOSTS
            ),
            None,
        )

        if self._page is None:
            self._page = pages[0] if pages else await self._context.new_page()
            await self._page.goto(
                "https://www.perplexity.ai/",
                wait_until="domcontentloaded",
            )

        editor = self._page.locator(
            "[data-composer='true'] div.composer-editable"
        ).first

        await editor.wait_for(
            state="visible",
            timeout=60_000,
        )

    async def stop(self) -> None:
        if self._context:
            await self._context.close()

        if self._pw:
            await self._pw.stop()

    async def browser_status(self) -> dict:
        if self._page is None:
            return {
                "started": False,
                "url": None,
                "title": None,
                "is_perplexity": False,
                "chat_type": "unavailable",
                "chat_id": None,
            }

        url = self._page.url
        title = await self._page.title()

        parsed = urlparse(url)
        host = parsed.netloc.lower()
        path_parts = [part for part in parsed.path.split("/") if part]

        chat_id = None
        if (
            len(path_parts) >= 2
            and path_parts[0] in {"search", "session"}
        ):
            chat_id = path_parts[1]

        is_perplexity = host in PERPLEXITY_HOSTS

        if not is_perplexity:
            chat_type = "other_page"
        elif chat_id:
            chat_type = "existing_chat"
        else:
            chat_type = "new_or_home"

        return {
            "started": True,
            "url": url,
            "title": title,
            "is_perplexity": is_perplexity,
            "chat_type": chat_type,
            "chat_id": chat_id,
        }

    async def _copy_last(
        self,
        entry_id: str,
        timeout_ms: int = 1_500,
    ) -> str | None:
        query = self._page.locator(
            "[data-workflow-entry="
            + json.dumps(entry_id)
            + "]"
        )

        query_count = await query.count()
        if query_count == 0:
            return None
        if query_count != 1:
            raise RuntimeError("Identificador de consulta duplicado.")

        parent = query.locator(
            "xpath=ancestor::*["
            ".//*[@data-workflow-final-text]"
            "][1]"
        )

        if await parent.count() == 0:
            return None

        wrapper = parent.locator(":scope > *").filter(
            has=query
        )

        if await wrapper.count() != 1:
            raise RuntimeError(
                "Não foi possível isolar o bloco da consulta."
            )

        neighbor = wrapper.locator(
            "xpath=following-sibling::*[1]"
        )
        response = neighbor.locator(
            "[data-workflow-final-text]"
        )

        response_count = await response.count()
        if response_count == 0:
            return None
        if response_count != 1:
            raise RuntimeError(
                "Mais de uma resposta no bloco vizinho."
            )

        button = response.get_by_role(
            "button",
            name="Copiar",
            exact=True,
        )

        button_count = await button.count()
        if button_count == 0:
            return None
        if button_count != 1:
            raise RuntimeError(
                "Mais de um botão Copiar na resposta."
            )

        try:
            await button.wait_for(
                state="visible",
                timeout=timeout_ms,
            )
            await self._page.evaluate(
                "navigator.clipboard.writeText('')"
            )
            await button.click(timeout=5_000)
            await asyncio.sleep(0.15)

            text = await self._page.evaluate(
                "navigator.clipboard.readText()"
            )
            return text.strip() or None

        except PlaywrightTimeoutError:
            return None

    async def _capture_dom(
        self,
        diagnostic_id: str,
        phase: str,
    ) -> None:
        try:
            structure = await self._page.evaluate(
                r"""
                () => {
                    const describe = (element) => {
                        const attributes = {};

                        for (const name of [
                            "id",
                            "class",
                            "role",
                            "aria-label",
                            "aria-busy",
                            "aria-disabled",
                            "aria-live",
                            "data-testid",
                            "data-state",
                            "data-message-id",
                            "data-turn-id"
                        ]) {
                            const value = element.getAttribute(name);

                            if (value !== null) {
                                attributes[name] = value.slice(0, 300);
                            }
                        }

                        const rect = element.getBoundingClientRect();
                        const style = getComputedStyle(element);

                        return {
                            tag: element.tagName.toLowerCase(),
                            attributes,
                            visible: (
                                rect.width > 0 &&
                                rect.height > 0 &&
                                style.visibility !== "hidden" &&
                                style.display !== "none"
                            ),
                            disabled: Boolean(element.disabled),
                            child_count: element.children.length
                        };
                    };

                    const ancestors = (element) => {
                        const result = [];
                        let current = element;

                        for (
                            let depth = 0;
                            current && depth < 16;
                            depth++, current = current.parentElement
                        ) {
                            const metadata = describe(current);

                            metadata.response_count = current.querySelectorAll(
                                "[data-workflow-final-text]"
                            ).length;

                            metadata.copy_count = current.querySelectorAll(
                                "button[aria-label='Copiar']"
                            ).length;

                            metadata.data_attributes = Object.fromEntries(
                                Array.from(current.attributes)
                                    .filter(attribute =>
                                        attribute.name.startsWith("data-")
                                    )
                                    .map(attribute => [
                                        attribute.name,
                                        attribute.value.slice(0, 160)
                                    ])
                            );

                            metadata.controls = Array.from(
                                current.querySelectorAll(
                                    "button, [role='button']"
                                )
                            ).slice(0, 20).map(button => (
                                button.getAttribute("aria-label") ||
                                button.getAttribute("title") ||
                                ""
                            ).slice(0, 80));

                            result.push(metadata);
                        }

                        return result;
                    };

                    const editor = document.querySelector("#ask-input");

                    const buttons = Array.from(
                        document.querySelectorAll(
                            "button, [role='button']"
                        )
                    );

                    const copyButtons = buttons.filter((button) => {
                        const label = (
                            button.getAttribute("aria-label") || ""
                        ).trim();

                        const text = (button.innerText || "").trim();

                        return (
                            /^(copiar|copy)$/i.test(label) ||
                            /^(copiar|copy)$/i.test(text)
                        );
                    });

                    const namedButtons = buttons.flatMap((button) => {
                        const label = (
                            button.getAttribute("aria-label") ||
                            button.getAttribute("title") ||
                            button.innerText ||
                            ""
                        ).trim();

                        if (!label) {
                            return [];
                        }

                        return [{
                            ...describe(button),
                            name: label.slice(0, 100)
                        }];
                    });

                    const responseBlocks = Array.from(
                        document.querySelectorAll(
                            "[data-workflow-final-text]"
                        )
                    );

                    const responseStructure = responseBlocks
                        .slice(-3)
                        .map((response) => {
                            const candidates = [];
                            let current = response.parentElement;

                            for (
                                let depth = 1;
                                current && depth <= 12;
                                depth++, current = current.parentElement
                            ) {
                                const queryCopies = current.querySelectorAll(
                                    "button[aria-label='Copiar consulta']"
                                ).length;

                                if (queryCopies > 0) {
                                    candidates.push({
                                        depth,
                                        ...describe(current),
                                        query_copy_count: queryCopies,
                                        response_count: current.querySelectorAll(
                                            "[data-workflow-final-text]"
                                        ).length,
                                        footer_count: current.querySelectorAll(
                                            "[data-workflow-text-footer]"
                                        ).length,
                                        data_attributes: Object.fromEntries(
                                            Array.from(current.attributes)
                                                .filter(attribute =>
                                                    attribute.name.startsWith(
                                                        "data-"
                                                    )
                                                )
                                                .map(attribute => [
                                                    attribute.name,
                                                    attribute.value.slice(
                                                        0, 160
                                                    )
                                                ])
                                        )
                                    });

                                    if (candidates.length >= 3) {
                                        break;
                                    }
                                }
                            }

                            return {
                                response: describe(response),
                                ancestors: ancestors(response),
                                footer_count: response.querySelectorAll(
                                    "[data-workflow-text-footer]"
                                ).length,
                                turn_candidates: candidates
                            };
                        });

                    return {
                        response_block_count: responseBlocks.length,
                        response_structure: responseStructure,
                        editor: editor ? ancestors(editor) : null,
                        copy_button_count: copyButtons.length,
                        copy_buttons: copyButtons.slice(-4).map(ancestors),
                        named_buttons: namedButtons.slice(-40),
                        busy_elements: Array.from(
                            document.querySelectorAll(
                                "[aria-busy='true']"
                            )
                        ).slice(-20).map(describe)
                    };
                }
                """
            )

            DOM_CAPTURE_DIR.mkdir(
                parents=True,
                exist_ok=True,
            )

            path = (
                DOM_CAPTURE_DIR
                / f"{diagnostic_id}_{phase}.json"
            )

            path.write_text(
                json.dumps(
                    {
                        "diagnostic_id": diagnostic_id,
                        "phase": phase,
                        "structure": structure,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

            print(f"[web-dom] Captura: {path}")

        except Exception as error:
            # O diagnóstico não deve interromper o fluxo existente.
            print(
                "[web-dom] Falha no diagnóstico: "
                f"{type(error).__name__}: {error}"
            )


    async def ask(
        self,
        prompt: str,
        timeout_s: float = 120,
    ) -> str:
        async with self._lock:
            diagnostic_id = f"dom_{uuid.uuid4().hex}"
            entries = self._page.locator("[data-workflow-entry]")

            await self._capture_dom(diagnostic_id, "before")

            before_ids = set(await entries.evaluate_all(
                "(elements) => elements.map("
                "el => el.getAttribute('data-workflow-entry'))"
            ))

            print(
                "[perplexity-client] Antes do envio: "
                f"consultas={len(before_ids)}"
            )

            editor = self._page.locator(
                "[data-composer='true'] div.composer-editable"
            ).first

            await editor.wait_for(
                state="visible",
                timeout=60_000,
            )
            await editor.click()
            await editor.fill(prompt)
            await editor.press("Enter")

            loop = asyncio.get_running_loop()
            deadline = loop.time() + timeout_s

            await self._capture_dom(diagnostic_id, "submitted")

            target_id = None
            previous = None
            observed_text = False
            last_observation = None
            last_generation_state = None
            generation_seen = False

            while loop.time() < deadline:
                await asyncio.sleep(2)

                stop_visible = await self._page.get_by_role(
                    "button",
                    name="Interromper resposta (Esc)",
                    exact=True,
                ).is_visible()

                send_visible = await self._page.get_by_role(
                    "button",
                    name="Enviar",
                    exact=True,
                ).is_visible()

                generation_state = (stop_visible, send_visible)

                if generation_state != last_generation_state:
                    print(
                        "[perplexity-client] Geração: "
                        f"interromper={stop_visible}; "
                        f"enviar={send_visible}"
                    )
                    last_generation_state = generation_state

                if stop_visible:
                    generation_seen = True

                generation_finished = (
                    generation_seen
                    and not stop_visible
                    and send_visible
                )

                generation_unobserved = (
                    not generation_seen
                    and not stop_visible
                    and send_visible
                )

                if not generation_finished and not generation_unobserved:
                    previous = None
                    continue

                if generation_unobserved:
                    print(
                        "[perplexity-client] Geração rápida: "
                        "transição de conclusão não observada."
                    )

                current_ids = set(await entries.evaluate_all(
                    "(elements) => elements.map("
                    "el => el.getAttribute('data-workflow-entry'))"
                ))
                new_ids = current_ids - before_ids

                if any(not value for value in new_ids):
                    raise RuntimeError(
                        "Consulta nova sem identificador válido."
                    )

                if len(new_ids) > 1:
                    await self._capture_dom(
                        diagnostic_id, "ambiguous_entries"
                    )
                    raise RuntimeError(
                        "Mais de uma consulta nova detectada."
                    )

                if target_id is None:
                    if not new_ids:
                        continue

                    target_id = next(iter(new_ids))
                    print(
                        "[perplexity-client] Consulta alvo: "
                        f"entry={target_id}"
                    )

                elif new_ids and new_ids != {target_id}:
                    raise RuntimeError(
                        "Outra consulta apareceu durante a captura."
                    )

                if target_id not in current_ids:
                    previous = None
                    continue

                text = await self._copy_last(entry_id=target_id)
                observation = (target_id, text)

                if observation != last_observation:
                    print(
                        "[perplexity-client] Cópia associada: "
                        f"entry={target_id}; "
                        f"caracteres={len(text) if text else 0}"
                    )
                    last_observation = observation

                if not text:
                    previous = None
                    continue

                if not observed_text:
                    observed_text = True
                    await self._capture_dom(
                        diagnostic_id, "first_changed_text"
                    )

                if text == previous:
                    await self._capture_dom(
                        diagnostic_id, "accepted"
                    )
                    print(
                        "[perplexity-client] Texto aceito: "
                        f"entry={target_id}"
                    )
                    return text

                previous = text

            await self._capture_dom(diagnostic_id, "timeout")
            raise TimeoutError(
                "Resposta da consulta nova não obtida "
                "dentro do tempo limite."
            )
