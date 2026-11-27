# Changelog

## 0.6.19 (2026-11-28)

- Updated: clearer offline workflow descriptions in the Zovo Pro panel for checkpoint diff, full tensor scan, edited copy export, and module summary.
- Updated: README companion links for Open VSX editors (Cursor, Windsurf, VSCodium) and link to `vscode.zovo.one/open-vsx/`.
- No price change. Free features stay free. Nothing shows when a file opens.

## 0.6.18 (2026-11-24)

- Changed: the Zovo Pro checkout tag now names the editor host (for example VS Code, Cursor, Windsurf or VSCodium) and shows the current editor name in prompts.
- Changed: choosing "Not now (tell us why)" in the Zovo Pro window now closes the window in the editor without opening a browser tab.
- Added: a link to the extension page on zovo.one in the README.
- No price change. Free features stay free. Nothing shows when a file opens.

## 0.6.17 (2026-11-21)

- Each Zovo Pro tool is now where you work. It is in the Pro tools row, in the Explorer right-click menu ("Zovo Pro: <tool>") and in the Command Palette as "<tool> (Pro, 1 free try)".
- After a free action, the Pro tools row shows one line for a related tool. After Copy values: "Also: Scan Tensors for NaN, Inf and Zeros (1 free try)". After Save as .npy or CSV: "Also: Save Edited Copy (1 free try)". After a copy of a name or shape: "Also: Summary by Module and Dtype (1 free try)". After the viewer reloads a rewritten file: "Also: Compare Two Checkpoints (1 free try)". The first click runs the free try. A later click opens the Zovo Pro window.
- The Zovo Pro window and this README say: "Pay once. Key works offline, no account. 14-day refund." The seller is Zovo.
- The rating question shows one time at most, after 3 files opened on 2 different days, and never after the Zovo Pro window.
- No price change. Free features stay free. Nothing shows when a file opens.

## 0.6.16 (2026-11-20)

- Changed: after you click "Pay USD 19 by card", the Zovo Pro window no longer shows the GitHub Sponsors button. This stops a second payment for the same key. The order stays: the 7-day trial first (until you start it), then the card, then GitHub Sponsors.
- Fixed: a vscode:// license link with no valid key now shows one error message. Before, nothing happened.
- Changed: the Zovo Pro links ("Get Zovo Pro" and "Zovo Pro, USD 19") now open the Zovo Pro window in VS Code. Before, they opened a web page. The window opens only when you click a link.
- Changed: in the Zovo Pro window, "Pay USD 19 by card" is now before "Pay with GitHub Sponsors". Until you start a trial, the 7-day trial button stays first. The card button opens the card page directly.
- No price change. Free features stay free. Nothing shows when a file opens.

## 0.6.15 (2026-11-19)

- New: a 7-day trial of all Pro tools. The Zovo Pro window opens only when you click a Pro tool after its free try. Its first button is now "Try all Pro tools for 7 days, free, no card". The trial starts only when you click that button. No card and no account are necessary.
- During the trial, every Pro tool works and uses no free try. A status bar item shows the days left while a Tensor Viewer tab is active. The trial ends on its own after 7 days. Then each Pro tool you did not use before has its free try again.
- The setting `zovo.tensor.trial.enabled` removes the trial button when you set it to off.
- No price change. Free features stay free. Nothing shows when a file opens.

## 0.6.14 (2026-11-18)

- Each Zovo Pro tool in the Pro tools row now has a small "PRO" mark. After you use its free try, it also has a lock mark. The status bar Pro tools list shows the same marks ("PRO", and a lock after the free try).
- The Zovo Pro window opens only when you click a Pro tool after its free try. Its first button is now "Pay with GitHub Sponsors (USD 19 once)". The card button is second. "See details" is third and opens the Zovo Pro page on license.zovo.one, as before.
- The Zovo Pro window also says "Free features stay free. USD 19 once funds the Pro tools." and the number of files you opened with NumPy Viewer. Only this computer keeps that number. It is not sent anywhere.
- No price change. Free features stay free. Each Pro tool still has 1 free try. Nothing shows when a file opens.

## 0.6.13 (2026-11-17)

- README: a new "Teams and companies" section. Zovo Pro Team (USD 59 once, a team of 5) is the company licence. Commercial use is allowed, the key works offline, and you can ask for an invoice with your tax ID.
- No code change. Prices, the free try and the free features are unchanged. Nothing new shows on open.

## 0.6.12 (2026-11-16)

- Right after you use the free try of a Zovo Pro tool, the Pro tools row in the viewer shows one line: "You used your free try of <tool> on <file>. Zovo Pro keeps it on, USD 19 once. See Zovo Pro". It is a line in the row, not a popup. The row's close button hides it.
- The status bar item names a Pro tool you have not tried yet, for example "<tool>: 1 free try". When every free try is used, it says "Pro tools" again.
- The Zovo Pro window after the free try is shorter. It names the tool and the file of your free try, and its first button is "See Zovo Pro (USD 19 once)". That button opens the same Zovo Pro page on license.zovo.one as before.
- "Zovo Pro, USD 19" in the viewer footer opens that Zovo Pro page directly. The "Zovo Pro" tab still opens from the Command Palette.
- No price change. Free features stay free. Each Pro tool still has 1 free try. Nothing shows when a file opens.

## 0.6.11 (2026-11-15)

- "Get Zovo Pro" in the Pro tools row and in the status bar Pro tools list now opens the Zovo Pro buy page on license.zovo.one directly, the same page the Pro panel's "Pay by card" opens. The "Zovo Pro" tab still opens from the Command Palette. Nothing opens unless you click.
- Command Palette: "Get Zovo Pro (USD 19 once, all Zovo extensions)", without a count of extensions.
- No price change. Free features stay free; each Pro tool still has 1 free try.

## 0.6.10 (2026-11-15)

- New Pro tool, Save an edited copy: keep or drop tensors, rename them (one by one or by replacing a prefix), cast them to float32, float16, bfloat16 or int8, edit the safetensors metadata, and save a new `.safetensors` or `.npz` file. The open file is never changed. Values are read and written a run at a time, and the copy is read back before it counts. Casts that round values are marked, and the saved message says how many values became Inf.
- New Pro tool, Summary by module and dtype: parameters and bytes per module, as a tree by the dotted parts of the names, and per type, with the size of all weights at float32, float16, int8 and 4-bit. Save it as Markdown, CSV or JSON.
- Each new tool has 1 free try, like the other Pro tools. Every use counts, in any file. Cancel, Escape and errors use no try. They are in the viewer header, the Pro tools row, the Command Palette, the Explorer menu and the Zovo Pro tab.
- Prices and free features are unchanged. Nothing new shows on open.

## 0.6.9 (2026-11-15)

- Pro tools now have 1 free try each (it was 3). The first use of a Pro tool runs in full; the next click on it opens its Pro window. If you already used a tool before this update, its next use opens the Pro window too. Keys and Pro stay as they are, and nothing that is free became Pro.
- The Pro tools row, the status bar list, the button tips and the Zovo Pro tab say "1 free try" or "0 tries left", and the Pro window says "You used the free try of" the tool. Prices and free features are unchanged. Nothing new shows on open.
- The Pro tools row in the viewer now shows the tries left when you come back to the viewer tab after a Pro tool ran (it showed the count from when the tab opened).

## 0.6.8 (2026-11-14)

- After paying by card, "Open in VS Code" on the license page turns Zovo Pro on here in one click, with one message. VS Code asks first whether NumPy Viewer may open the link. A link with a broken or wrong key changes nothing and shows one error. "Copy key" and "Enter a key" still work.
- The window of a Pro tool with no free tries left starts with one line on what Zovo Pro is (one key, every Zovo extension, for life, USD 19 once), shows how many free tries you used of each other Pro tool ("1 of 3 free tries used"), and ends with the name the card page shows (BeLikeNative, our payments account).
- Its "Pay by card (USD 19)" button now opens the Zovo Pro page on license.zovo.one at once. "Get Zovo Pro" elsewhere still opens the Zovo Pro tab first; its "Pay by card" button now sits right under the price.
- New button in that window only: "Not now (tell us why)". It opens a page where you can pick a reason in one click. Cancel still just closes the window.
- The Zovo Pro page opens in your VS Code display language when it has that language.

Prices and free features are unchanged. Nothing new shows on open.

## 0.6.7 (2026-11-13)

- "Get Zovo Pro" now opens a short "Zovo Pro" tab in VS Code first, before any web page. It lists the Pro tools of this extension with one line each and the free tries you have left, the price and the team price, how the key arrives, and who sells it. "Pay by card" and "Other ways (GitHub Sponsors, PayPal)" are on that tab. It opens only when you click Get Zovo Pro, never by itself.
- New command "Zovo Pro: Enter a key", for the key from the card page.
- New Marketplace name: "NumPy Viewer: NPZ, Safetensors" (was "NPZ Viewer & NPY Viewer, PyTorch, GGUF & Safetensors (NumPy Viewer)"), with a new short description and search keywords. Nothing else about the extension changed.

## 0.6.6 (2026-11-12)

- "Pro tools" in the status bar while a tensor file is open in the viewer and its tab is the active one. A click opens a short list of the Pro tools with their free tries left ("3 free tries", "2 tries left"), then "Get Zovo Pro". Nothing opens by itself. The item is not there on other tabs, when Zovo Pro is on, when "Show Pro Features" is off, or after × on the Pro tools row. Right-click the status bar to hide it for good.
- The same list is in the "..." menu at the top right of the viewer, as "Zovo Pro Tools".
- The README opens with one line on what it does, a short recording of the extension in VS Code, what is free, and the Zovo Pro line (same price). The old opening text follows under "More about it".

## 0.6.5 (2026-11-12)

- A small "Pro tools" row under the viewer header: Scan Tensors for NaN, Inf and Zeros and Compare Two Checkpoints, each with its free tries left ("3 free tries", "2 tries left"), then "Get Zovo Pro". It sits above the tensor list, never over it. Click × to hide it until VS Code restarts. It does not show when Zovo Pro is on or when "Show Pro Features" is off.
- Explorer right-click: the Pro entries are now named "Zovo Pro: Scan Tensors for NaN, Inf and Zeros" and "Zovo Pro: Compare Two Checkpoints".
- The README and the GitHub Sponsors reply name only the Zovo Pro prices (USD 19, team USD 59).

## 0.6.4 (2026-11-11)

- Zovo Pro links ("Zovo Pro, USD 19" and "Get Zovo Pro") now open one short list: Pay by card (USD 19, no account) first, then GitHub Sponsors, PayPal and Enter a key. Nothing about Pro shows when a file opens.
- The rating question waits for a better moment: the 2nd file that opens at least 30 minutes after the first, and never in a window's first 2 minutes. At most 2 asks in all; `tensorViewer.askForRating` turns it off.
- README: the first screen shows what the extension does, a screenshot, and what Zovo Pro adds.

## 0.6.3 (2026-11-10)

- Zovo Pro panel: Pay by card (USD 19) comes first, then GitHub Sponsors, PayPal and Enter a key. A Pay by card command is in the Zovo Pro palette group. After a card payment the checkout page shows your license key.
- README: the first line says what Zovo Pro costs and adds here, and Getting Pro explains the card checkout.
- Nothing else changed: everything free stays free, and nothing about Pro shows until you start a Pro tool.

## 0.6.1 (2026-11-10)

### Links to other Zovo extensions

- "More free viewers" now starts with the Zovo extensions most related to this one. Picking one opens its Marketplace page, where you choose to install it.
- The README has a "Support Zovo" section with GitHub Sponsors and the developer's GitHub profile, and "More tools by Zovo" lists related extensions.
- The walkthrough ends with a step that links free Zovo extensions for the files that often come with this one. A link opens the extension page; nothing installs on its own.
- The footer reads "Rate · More free viewers · Zovo Pro, USD 19 · PayPal · Hide". "Zovo Pro, USD 19" and the Marketplace Sponsor button open the Zovo Pro tier; "PayPal" opens the PayPal steps with the amount.

### Zovo Pro

- Zovo Pro buy path: the Pro message names the other Pro tools in NumPy Viewer and the number of Zovo extensions Pro covers, with 4 buttons: Get Zovo Pro (USD 19), Pay with PayPal, I already paid, Cancel. "I already paid" turns Pro on with GitHub Sponsors or a license key.
- Turn Zovo Pro on once per computer: the other Zovo extensions you have pick it up from `~/.zovo/pro.json`, with no second sign-in or paste. After you activate Pro, you get one offer to turn it on in your other Zovo tools; "Not now" is final.
- "Support the developer" lists Zovo Pro first. Every Pro link opens the USD 19 Zovo Pro tier on GitHub Sponsors, not the general Sponsors page.
- The 5 Zovo Pro commands share one "Zovo Pro" group in the Command Palette, with the same names in every Zovo extension.

Nothing that was free changed. No popup on open.

## 0.6.0 (2026-11-09)

Everything that was free stays free. New, with the optional Zovo Pro (USD 19 once for every Zovo viewer; each tool has 3 free tries on your computer):

- Compare two checkpoints: every tensor of two files, value by value. Max and mean absolute difference, RMSE, relative L2 error, cosine similarity, the count of values that differ and where the largest one is. Tensors in one file only, shape and type changes are listed. Works across formats, on quantized GGUF tensors and on Fortran-order arrays. Names also match without a `module.` or `_orig_mod.` prefix.
- Scan all tensors: every value of every tensor, no sampling. Flags NaN, Inf, all-zero and constant tensors and float values of 10,000 or more, with exact min, max, mean, std and L2 norm. On a file with no readable tensor (for example a pickle the viewer will not run), it says so and does not use a free try.
- Both open a report you can filter and save as CSV, Markdown or JSON, and both can be cancelled.
- "Compare with..." and "Scan all tensors" buttons at the top of the viewer, Command Palette commands, and Explorer menu entries. `tensorViewer.showProFeatures: false` hides them.
- Buying Zovo Pro: the README lists the PayPal steps (USD 19, or USD 59 for a team of 5) and the transaction ID form.

Also:

- The rating question comes after 2 files that opened without an error in 2 sessions at least 4 hours apart (was 3 files on 2 calendar days). It still never shows after an error, at most twice in all, and the setting turns it off.
- A file with no tensor (for example a pickle that only calls os.system) no longer counts toward the rating question.
- "Rate it" and the Rate link in the footer open the review page of the store your editor installs from: the Visual Studio Marketplace in VS Code, Open VSX in Cursor, Windsurf, VSCodium and other editors that use Open VSX.
- Rate is now the first footer link.

## 0.4.1 (2026-11-09)

- PayPal is now in the footer links and in the README "Support Zovo" section, next to GitHub Sponsors. Both are optional; the viewer works the same without them.
- README: a short "Free and Zovo Pro" note. This viewer stays free and complete; nothing in it becomes paid.
- No change to how files open or look.

## 0.4.0 (2026-11-08)

### PyTorch files

- Opens PyTorch files: `.pt`, `.pth`, `.ckpt` and `pytorch_model*.bin`. Every tensor is listed by its full name with dtype and shape, and a click shows stats, a heatmap and the values. This covers state dicts, training checkpoints with optimizer state, Lightning checkpoints, whole saved models, TorchScript files and the format from before PyTorch 1.6. Epoch, step and loss show in the header.
- The pickle in a PyTorch file is read without running it, with an allow-list of tensor rebuilders and plain containers. Other Python names are rated in the Metadata tab, risky ones (such as `os.system`) show a warning, and the header says whether `torch.load(weights_only=True)` should load the file.
- A plain-text Python `.pth` path file (the kind in site-packages) opens in the text editor, as before. Only files that are not PyTorch files and read as text take this path.
- Files that share one value many times, or contain themselves, open at once. A crafted file could keep the viewer busy for minutes before.
- More names are rated risky, such as `_posixsubprocess`, `pydoc`, `io.open`, `torch.jit.load` and `torch.utils.cpp_extension`.

### Auto-reload, listing name and rating

- Auto-reload: the view reads the file again when it changes on disk and keeps the selected tensor, filter and tab. Setting: `tensorViewer.autoReload`.
- Marketplace name is now "NPZ Viewer & NPY Viewer, PyTorch, GGUF & Safetensors (NumPy Viewer)". The extension id, commands and settings stay the same.
- The rating question now comes after 3 files that opened without an error on 2 different days, and never after an error. "Later" asks one more time after 7 days, "No thanks" ends it, and it never asks more than 2 times. `tensorViewer.askForRating: false` turns it off.

## 0.3.2 (2026-11-08)

- The "More free viewers" list and the README now use the current Marketplace names and include the newest Zovo extensions: ZIP, GCode, EPUB, HAR, font and audio viewers.

## 0.3.1 (2026-11-07)

- The Marketplace name is now "NPZ Viewer & NPY Viewer, GGUF & Safetensors (NumPy Viewer)" (it was "NPZ & NPY Viewer, GGUF & Safetensors (NumPy Viewer)"). The extension id, commands and settings stay the same.

## 0.3.0 (2026-11-07)

- Arrays as pictures. Any array shaped `(H, W)`, `(H, W, C)` or `(C, H, W)` with 1, 3 or 4 channels, with any number of leading frame dimensions, shows in an Image section. You can pick the layout, the frame and the value range. Only the rows the picture needs are read. Before, only `(H, W, 3)` uint8 arrays were drawn.
- Raw binary arrays. "Open as Raw Array..." (Explorer right-click on `.bin`, `.raw`, `.dat` and similar, or the Command Palette) reads files from `ndarray.tofile()` with the dtype, shape, header size and byte order you give. Stats, values, pictures and Save as .npy work as for `.npy`. The layout is kept per file, and "Change type and shape..." changes it.
- An empty file now shows "is empty (0 bytes)" instead of a parse error.
- Marketplace name is now "NPZ & NPY Viewer, GGUF & Safetensors (NumPy Viewer)", so a search for NPZ viewer finds it. The extension ID, settings and commands stay the same.

## 0.2.4 (2026-11-07)

- "More free viewers" now starts with the Zovo extensions most related to this one. Picking one opens its Marketplace page, where you choose to install it.
- The README has a "Support Zovo" section with GitHub Sponsors and the developer's GitHub profile, and "More tools by Zovo" lists related extensions.

## 0.2.3 (2026-11-07)

- The footer under the viewer has a "Rate" link next to Sponsor and More free viewers. It opens the review page of this extension on the Marketplace. Nothing pops up and nothing asks you for a rating. "Hide" still hides the whole line.
- Marketplace search keywords updated.

## 0.2.2 (2026-11-07)

- The "More free viewers" list and the README list now show the 15 Zovo extensions on the Marketplace under their current names, and 12 that are coming soon.
- Extensions for related files now come first, starting with HDF5 & NetCDF Explorer (H5 Viewer) and CSV Viewer, Excel Viewer & Parquet Viewer.

## 0.2.1 (2026-11-07)

- The Marketplace name is now "GGUF, Safetensors & NPY Viewer (NumPy Viewer)", so a search for NumPy viewer finds it. The extension ID, settings and commands stay the same, and "tensor viewer" stays in the tags.

## 0.2.0 (2026-11-06)

- New Values table under the heatmap. It shows the numbers of any tensor, 32 rows at a time, read by offset so big files stay fast. Page with the arrow buttons or type a row or column number. Pick Auto, Exact, 2, 4 or 8 decimals, or Scientific. Hover a cell for its index and exact value. "Copy values" copies the page as tab-separated text.
- GGUF quant values are shown after dequantizing. float16, bfloat16 and FP8 show their exact float32 value. Complex numbers show as `3+4j`.
- Tensors with 3 or more dimensions get a Slice field, such as `[5, :, :]`. A tick box makes the stats, the heatmap and Save use that slice too.
- New "Save as .npy..." and "Save as CSV..." buttons write a tensor or a slice to a file you pick. Types NumPy knows are copied byte for byte, and bfloat16, FP8 and GGUF quants are written as float32. The file is written in chunks with a progress bar you can cancel. Tensor Viewer refuses to write over the file it is showing.
- "Opened in" no longer grows when you come back to a tab that was in the background.

## 0.1.4 (2026-11-06)

- The Marketplace page now starts with a screenshot of a real VS Code window with a GGUF model and a tensor heatmap, and a short GIF of filtering and opening tensors. Both were made from generated sample files. The images load from the GitHub repo and are not packed into the extension, so the download size stays the same.

## 0.1.3 (2026-11-06)

- A small line at the bottom right of the viewer has two links, "Sponsor" (GitHub Sponsors) and "More free viewers". The new setting `tensorViewer.showSupportLinks` (default `true`) hides it, and so does the "Hide" link next to them. There is no popup, and nothing is sent anywhere.
- New commands "Tensor Viewer: Support the developer" and "Tensor Viewer: More free viewers". The second one lists the other Zovo extensions and installs only the one you pick. Ones that are not on the Marketplace yet open their GitHub page.
- The listing gets a Sponsor button. The README has a short Support section and lists all Zovo extensions.

## 0.1.2 (2026-11-06)

- Tensor Viewer asks one time for a Marketplace rating. It counts each success (an opened tensor file). After 5 of them, and no sooner than 2 days after the first, it shows a small message with "Rate it", "Later" and "Don't ask again". "Later" waits for 20 more, at most two more times. It never shows in your first session, more than once per session, when the window is not focused, or in a remote or untrusted workspace.
- New setting `tensorViewer.askForRating` (default `true`) turns it off. Nothing is sent anywhere; "Rate it" only opens the review page in your browser.

## 0.1.1 (2026-11-06)

- Listing only, no change to the extension. The display name is now "GGUF, Safetensors & NPY Tensor Viewer" and the description is one sentence, so the listing uses the words people search for (gguf (28), npy (16)).
- The 30 keywords start with the most searched terms.
- The README ends with links to the other Zovo extensions.

## 0.1.0

First release. Opens .npy, .npz, .safetensors and .gguf files offline. Tensor table with search and sort, GGUF metadata and tokenizer summary, total parameter count, per-tensor stats, histogram, heatmap, line plot and image view. Decodes F32, F16, BF16, FP8, the integer types, and the GGUF quant types Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q4_K, Q5_K and Q6_K.
