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

    private fun startSyntheticCamera() {
        openTab("Start live tracking")
        ui.waitUntil(60_000) {
            ui.onAllNodesWithText("Looking for a face…").fetchSemanticsNodes().isNotEmpty()
        }
    }

    @Test fun sampleWorksAcrossAllFourTabs() {
        // MainActivity starts the bundled sample automatically on launch.
        ui.onNodeWithText("Scan & Age").assertIsSelected()
        openTab("MAE Rebuild")
        ui.waitUntil(120_000) {
            ui.onAllNodesWithText("Pixel MSE Loss", substring = true).fetchSemanticsNodes().isNotEmpty()
        }
        openTab("AI Heatmap")
        ui.onNodeWithText("12L × 12H VIT ATTENTION ROLLOUT").assertExists()
        openTab("Face Mesh")
        ui.waitUntil(30_000) {
            ui.onAllNodesWithText("729 landmarks").fetchSemanticsNodes().isNotEmpty()
        }
        ui.onNodeWithContentDescription("Face 1 with 729 predicted landmarks").assertIsDisplayed()
        val screenshot = ui.onRoot().captureToImage()
        ui.activity.openFileOutput("mesh-test.png", 0).use {
            screenshot.asAndroidBitmap().compress(android.graphics.Bitmap.CompressFormat.PNG, 100, it)
        }
        ui.onNode(hasProgressBarRangeInfo(androidx.compose.ui.semantics.ProgressBarRangeInfo(0.9f, 0f..1f)))
            .performSemanticsAction(SemanticsActions.SetProgress) { it(0f) }
        ui.onNodeWithText("Point opacity   0%").assertExists()

        // Opt in only on a test emulator configured with an emulated front camera.
        if (InstrumentationRegistry.getArguments().getString("syntheticCamera") == "true") {
            startSyntheticCamera()
            openTab("Stop live tracking")
            ui.onNodeWithText("729 landmarks").assertExists()
            startSyntheticCamera()
            openTab("AI Heatmap")
            openTab("Face Mesh")
            ui.onNodeWithText("Start live tracking").assertExists()
            startSyntheticCamera()
            ui.activityRule.scenario.moveToState(androidx.lifecycle.Lifecycle.State.CREATED)
            ui.activityRule.scenario.moveToState(androidx.lifecycle.Lifecycle.State.RESUMED)
            ui.onNodeWithText("Start live tracking").assertExists()
            ui.onNodeWithText("729 landmarks").assertExists()
        }
    }
}
