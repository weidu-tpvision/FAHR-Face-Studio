package com.fahrface.mobile

import androidx.compose.ui.test.*
import androidx.compose.ui.test.junit4.createAndroidComposeRule
import androidx.compose.ui.semantics.SemanticsActions
import androidx.compose.ui.graphics.asAndroidBitmap
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Rule
import org.junit.Test

class FaceMeshTabTest {
    @get:Rule val ui = createAndroidComposeRule<MainActivity>()

    private fun openTab(label: String) {
        ui.onNode(hasText(label) and hasClickAction()).performClick()
    }

    private fun captureSample(name: String) {
        if (InstrumentationRegistry.getArguments().getString("syntheticCamera") != "true") return
        ui.waitForIdle()
        val capture = if (name in listOf("head", "attention", "expression", "animation", "texture", "turned", "smile")) {
            // The OpenGL head is rendered on a separate SurfaceView.
            val automation = InstrumentationRegistry.getInstrumentation().uiAutomation
            automation.waitForIdle(500, 5000)
            automation.takeScreenshot()
        } else ui.onRoot().captureToImage().asAndroidBitmap()
        ui.activity.openFileOutput("$name-test.png", 0).use {
            capture.compress(android.graphics.Bitmap.CompressFormat.PNG, 100, it)
        }
    }

    @Test fun portraitControlsAndDetectorSettings() {
        ui.waitUntil(120_000) {
            ui.onAllNodesWithText("Age difference").fetchSemanticsNodes().isNotEmpty()
        }
        ui.onNodeWithContentDescription("Show landmarks").performClick().assertIsOff()
        ui.onNodeWithContentDescription("Expand view").performClick()
        ui.onNodeWithText("Explain").assertDoesNotExist()
        ui.onNodeWithContentDescription("Restore view").performClick()
        ui.onNode(hasSetTextAction()).performTextClearance()
        ui.onNodeWithText("Age difference").assertDoesNotExist()
        ui.onNode(hasSetTextAction()).performTextReplacement("35")
        ui.onNode(hasSetTextAction()).performImeAction()
        ui.onNodeWithText("Age difference").assertExists()
        ui.onNodeWithContentDescription("Settings").performClick()
        ui.onNodeWithText("YuNet · Fast").performClick()
        ui.onNodeWithText("Apply").performClick()
        ui.waitUntil(120_000) {
            ui.onAllNodesWithText("Age difference").fetchSemanticsNodes().isNotEmpty()
        }
        ui.onNodeWithText("Research details").performScrollTo().performClick()
        ui.onNodeWithText("YuNet", substring = true, ignoreCase = true).assertExists()
    }

    private fun startSyntheticCamera() {
        openTab("Start live tracking")
        ui.waitUntil(60_000) {
            ui.onAllNodesWithText("Looking for a face…").fetchSemanticsNodes().isNotEmpty()
        }
    }

    @Test fun addReplaceAndRemoveSidePhotos() {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val context = instrumentation.targetContext
        val sample = java.io.File(context.cacheDir, "side-view-test.jpg")
        context.assets.open("sample_face.jpg").use { input ->
            sample.outputStream().use { output -> input.copyTo(output) }
        }
        // Stub only the external gallery. Exercise decoding, detection and refitting.
        val result = android.app.Instrumentation.ActivityResult(android.app.Activity.RESULT_OK,
            android.content.Intent().setData(android.net.Uri.fromFile(sample)))
        val filter = android.content.IntentFilter(android.content.Intent.ACTION_GET_CONTENT).apply {
            addDataType("image/*")
            addCategory(android.content.Intent.CATEGORY_OPENABLE)
        }
        val monitor = instrumentation.addMonitor(filter, result, true)
        try {
            ui.waitUntil(120_000) {
                ui.onAllNodesWithText("Age difference").fetchSemanticsNodes().isNotEmpty()
            }
            openTab("3D Studio")
            ui.waitUntil(30_000) { ui.onAllNodesWithText("3D Head").fetchSemanticsNodes().isNotEmpty() }
            openTab("3D Head")
            fun waitForTexture() = ui.waitUntil(60_000) {
                ui.onAllNodes(hasText("Photo texture") and isSelected()).fetchSemanticsNodes().isNotEmpty()
            }
            fun choose(label: String, confirm: String) {
                val before = monitor.hits
                ui.onNodeWithContentDescription(label).assertIsEnabled().performSemanticsAction(SemanticsActions.OnClick)
                ui.waitUntil(10_000) { monitor.hits > before }
                try {
                    ui.waitUntil(60_000) {
                        ui.onAllNodes(hasText(confirm) and isEnabled()).fetchSemanticsNodes().isNotEmpty()
                    }
                } catch (e: ComposeTimeoutException) {
                    throw AssertionError("$label failed: " + ui.onNode(isDialog()).printToString(), e)
                }
            }
            waitForTexture()
            openTab("Photos · 1")
            choose("Choose right photo", "Use 2 photos")
            openTab("Use 2 photos")
            waitForTexture()
            openTab("Photos · 2")
            choose("Choose left photo", "Use 3 photos")
            choose("Choose right photo", "Use 3 photos")
            openTab("Use 3 photos")
            waitForTexture()
            ui.onNodeWithText("Fast").assertIsSelected()
            openTab("High Quality")
            waitForTexture()
            ui.onNodeWithText("High Quality").assertIsSelected()
            ui.onNodeWithText("Photos · 3").assertExists()
            openTab("Fast")
            waitForTexture()
            openTab("Photos · 3")
            ui.onAllNodesWithText("Remove")[0].performClick()
            openTab("Remove")
            openTab("Use front only")
            waitForTexture()
            ui.onNodeWithText("Photos · 1").assertExists()
        } finally {
            instrumentation.removeMonitor(monitor)
            sample.delete()
        }
    }

    @Test fun texturedHead() {
        ui.waitUntil(120_000) {
            ui.onAllNodesWithText("Age difference").fetchSemanticsNodes().isNotEmpty()
        }
        openTab("3D Studio")
        ui.waitUntil(30_000) { ui.onAllNodesWithText("3D Head").fetchSemanticsNodes().isNotEmpty() }
        openTab("3D Head")
        ui.waitUntil(60_000) {
            ui.onAllNodes(hasText("Photo texture") and isSelected()).fetchSemanticsNodes().isNotEmpty()
        }
        val texture = ui.onNodeWithText("Photo texture")
        openTab("Photos · 1")
        for (side in listOf("left", "right")) {
            ui.onNodeWithContentDescription("Choose $side photo").assertIsEnabled()
            val take = ui.onNodeWithContentDescription("Take $side photo").assertIsEnabled()
            if (InstrumentationRegistry.getArguments().getString("syntheticCamera") == "true") {
                take.performScrollTo().performClick()
                ui.onNodeWithText("Turn to your $side").assertExists()
                ui.waitUntil(30_000) {
                    ui.onAllNodesWithText("Capture in 3s").fetchSemanticsNodes().isNotEmpty()
                }
                openTab("Capture in 3s")
                ui.waitUntil(30_000) {
                    ui.onAllNodesWithText("Use photo").fetchSemanticsNodes().isNotEmpty()
                }
                openTab("Retake")
                ui.onNodeWithText("Turn to your $side").assertExists()
                openTab("Cancel")
                ui.onNodeWithText("Head photos · 1/3").assertExists()
            }
        }
        openTab("Use front only")
        texture.performScrollTo().performClick().assertIsNotSelected()
        texture.performClick().assertIsSelected()
        captureSample("texture")
        ui.onNodeWithContentDescription("Interactive 3D head").performTouchInput {
            swipe(center, center + androidx.compose.ui.geometry.Offset(width * .19f, 0f))
        }
        captureSample("turned")
        openTab("Reset view")
        openTab("Expressions")
        ui.onNodeWithContentDescription("Smile").performScrollTo()
            .performSemanticsAction(SemanticsActions.SetProgress) { it(1f) }
        texture.assertIsSelected()
        captureSample("smile")
    }

    @Test fun sampleWorksAcrossAllFourTabs() {
        // MainActivity starts the bundled sample automatically on launch.
        ui.onNodeWithText("Analyze").assertIsSelected()
        ui.waitUntil(120_000) {
            ui.onAllNodesWithText("Age difference").fetchSemanticsNodes().isNotEmpty() &&
                ui.onAllNodesWithText("Analyzing portrait on device…").fetchSemanticsNodes().isEmpty()
        }
        captureSample("analyze")
        openTab("Reconstruct")
        ui.waitUntil(120_000) {
            ui.onAllNodesWithContentDescription("Reconstructed").fetchSemanticsNodes().isNotEmpty()
        }
        captureSample("reconstruct")
        ui.onNodeWithText("Research details").performScrollTo().performClick()
        ui.onNodeWithText("Pixel MSE Loss", substring = true).assertExists()
        ui.onNodeWithText("New random mask").performScrollTo().performClick()
        ui.waitUntil(60_000) {
            ui.onAllNodesWithContentDescription("Reconstructed").fetchSemanticsNodes().isNotEmpty()
        }
        openTab("Explain")
        ui.onNodeWithText("Attention map").assertExists()
        captureSample("explain")
        ui.onNodeWithContentDescription("Show patch grid").performClick().assertIsOff()
        ui.onNodeWithContentDescription("Heatmap opacity")
            .performSemanticsAction(SemanticsActions.SetProgress) { it(0f) }
        ui.onNodeWithText("0%").assertExists()
        openTab("3D Studio")
        ui.waitUntil(30_000) {
            ui.onAllNodesWithText("729 landmarks").fetchSemanticsNodes().isNotEmpty()
        }
        ui.onNodeWithContentDescription("Face 1 with 729 predicted landmarks").assertIsDisplayed()
        captureSample("mesh")
        ui.onNode(hasProgressBarRangeInfo(androidx.compose.ui.semantics.ProgressBarRangeInfo(0.9f, 0f..1f)))
            .performSemanticsAction(SemanticsActions.SetProgress) { it(0f) }
        ui.onNodeWithText("Point opacity   0%").assertExists()

        openTab("3D Head")
        ui.waitUntil(60_000) {
            ui.onAllNodesWithContentDescription("Interactive 3D head").fetchSemanticsNodes().isNotEmpty()
        }
        val viewer = ui.onNodeWithContentDescription("Interactive 3D head")
        viewer.assertIsDisplayed()
        viewer.performTouchInput { swipeLeft() }
        ui.onNodeWithText("Reset view").performClick()
        ui.onNode(isToggleable()).performClick().assertIsOn()
        ui.onNode(isToggleable()).performClick().assertIsOff()
        if (InstrumentationRegistry.getArguments().getString("syntheticCamera") == "true") {
            viewer.performTouchInput {
                swipe(center, center + androidx.compose.ui.geometry.Offset(width * .19f, 0f))
            }
            captureSample("head")
        }
        val attention = ui.onNodeWithText("3D FAHR attention")
        attention.performScrollTo().assertIsEnabled().performClick().assertIsSelected()
        val opacity3d = ui.onNodeWithContentDescription("Attention opacity")
        opacity3d.performSemanticsAction(SemanticsActions.SetProgress) { it(.8f) }
        ui.onNodeWithText("80%").assertExists()
        if (InstrumentationRegistry.getArguments().getString("syntheticCamera") == "true") {
            ui.onNodeWithText("Export GLB").performScrollTo()
            captureSample("attention")
        }
        opacity3d.performSemanticsAction(SemanticsActions.SetProgress) { it(0f) }
        attention.performClick().assertIsNotSelected()
        attention.performClick()
        opacity3d.performSemanticsAction(SemanticsActions.SetProgress) { it(.65f) }
        openTab("Expressions")
        val smile = ui.onNodeWithContentDescription("Smile")
        smile.performScrollTo().performSemanticsAction(SemanticsActions.SetProgress) { it(1f) }
        ui.onNodeWithText("100%").assertExists()
        if (InstrumentationRegistry.getArguments().getString("syntheticCamera") == "true") {
            ui.onNodeWithText("Reset view").performClick()
            ui.onNodeWithText("Reset expressions").performScrollTo()
            viewer.assertIsDisplayed()
            captureSample("expression")
        }
        ui.onNodeWithText("Export OBJ").assertIsEnabled()
        ui.onNodeWithText("Export GLB").assertIsEnabled()
        if (InstrumentationRegistry.getArguments().getString("syntheticCamera") == "true") {
            ui.onNodeWithText("Start live animation").performScrollTo().performClick()
            ui.waitUntil(60_000) {
                ui.onAllNodesWithText("Looking for a face…").fetchSemanticsNodes().isNotEmpty()
            }
            attention.assertIsSelected()
            ui.onNodeWithText("Recenter pose").performScrollTo().performClick()
            ui.onNodeWithText("Export GLB").performScrollTo()
            captureSample("animation")
            ui.onNodeWithText("Stop live animation").performScrollTo().performClick()
            ui.onNodeWithText("100%").assertExists()
            ui.onNodeWithText("Start live animation").performScrollTo().performClick()
            ui.onNodeWithText("Recenter pose").assertExists()
            ui.activityRule.scenario.moveToState(androidx.lifecycle.Lifecycle.State.CREATED)
            ui.activityRule.scenario.moveToState(androidx.lifecycle.Lifecycle.State.RESUMED)
            ui.onNodeWithText("Start live animation").assertExists()
            ui.onNodeWithText("100%").assertExists()
        }
        ui.onNodeWithText("Reset expressions").performScrollTo().performClick()
        ui.onNodeWithText("100%").assertDoesNotExist()
        ui.onNodeWithText("Done").performScrollTo().performClick()
        ui.onNodeWithText("729 points").performScrollTo()
        openTab("729 points")
        ui.onNodeWithText("729 landmarks").assertExists()

        // Opt in only on a test emulator configured with an emulated front camera.
        if (InstrumentationRegistry.getArguments().getString("syntheticCamera") == "true") {
            startSyntheticCamera()
            openTab("Stop live tracking")
            ui.onNodeWithText("729 landmarks").assertExists()
            startSyntheticCamera()
            openTab("Explain")
            openTab("3D Studio")
            ui.onNodeWithText("Start live tracking").assertExists()
            startSyntheticCamera()
            ui.activityRule.scenario.moveToState(androidx.lifecycle.Lifecycle.State.CREATED)
            ui.activityRule.scenario.moveToState(androidx.lifecycle.Lifecycle.State.RESUMED)
            ui.onNodeWithText("Start live tracking").assertExists()
            ui.onNodeWithText("729 landmarks").assertExists()
        }
    }
}
